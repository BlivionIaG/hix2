#pragma once

#include "hix2_common.h"

struct Hix2SampleSmem {
    uint32_t s_cnt[256];
    float s_wval[8];
    uint32_t s_widx[8];
    float s_cand_v[1024];
    uint32_t s_cand_i[1024];
    uint32_t s_cand_n;
    uint32_t s_prefix_ok;
    uint32_t s_thresh;
    uint32_t s_win_tid;
    uint32_t s_out_tok;
    float s_thr;
};

__device__ __forceinline__ uint32_t hix2_float_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float hix2_ordered_u32_to_float(uint32_t u) {
    const uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __builtin_bit_cast(float, raw);
}

template <int Mask>
__device__ __forceinline__ void hix2_sample_wave_reduce_step(float& bv, uint32_t& bi, float& mv) {
    hix2_argmax_step<Mask>(bv, bi);
    mv = fminf(mv, hix2_shfl_xor_f32<Mask>(mv));
}

template <typename SmemPtrT = Hix2SampleSmem*>
__device__ __forceinline__ bool hix2_sample_lds_cands_256(
    SmemPtrT sm_ptr,
    uint32_t m_cand,
    float g_max,
    float inv_t,
    uint32_t top_k,
    float top_p,
    float u,
    float tot_all,
    uint32_t tid,
    uint32_t* out_tok) {
    auto& sm = *sm_ptr;
    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    if (m_cand == 0u || m_cand > 1024u) return false;
    if (m_cand == 1u && top_k > 0u) {
        *out_tok = sm.s_cand_i[0];
        return true;
    }
    uint32_t n_pad = 1u;
    while (n_pad < m_cand) n_pad <<= 1;
    for (uint32_t p = m_cand + tid; p < n_pad; p += 256u) {
        sm.s_cand_v[p] = -1.0e30f;
        sm.s_cand_i[p] = 0xFFFFFFFFu;
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= n_pad; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t pair = tid; pair < (n_pad >> 1); pair += 256u) {
                const uint32_t ix = (pair & ~(j - 1u)) * 2u + (pair & (j - 1u));
                const uint32_t iy = ix ^ j;
                const float vx = sm.s_cand_v[ix];
                const float vy = sm.s_cand_v[iy];
                const uint32_t idx_x = sm.s_cand_i[ix];
                const uint32_t idx_y = sm.s_cand_i[iy];
                const bool asc_order = ((ix & k) == 0u);
                const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
                if (asc_order ? !x_better : x_better) {
                    sm.s_cand_v[ix] = vy;
                    sm.s_cand_i[ix] = idx_y;
                    sm.s_cand_v[iy] = vx;
                    sm.s_cand_i[iy] = idx_x;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t k_lim = (top_k > 0u && top_k < m_cand) ? top_k : m_cand;
    for (uint32_t c = tid; c < k_lim; c += 256u) {
        sm.s_cand_v[c] = expf((sm.s_cand_v[c] - g_max) * inv_t);
    }
    __syncthreads();
    if (tid == 0u) {
        float cand_sum = 0.0f;
        for (uint32_t c = 0u; c < k_lim; ++c) cand_sum += sm.s_cand_v[c];
        const float tot_k = (top_k > 0u) ? cand_sum : tot_all;
        const bool nucleus_fits = (top_k > 0u) || (cand_sum >= top_p * tot_k);
        sm.s_win_tid = nucleus_fits ? 1u : 0u;
        if (nucleus_fits) {
            float tot_f = (top_k > 0u) ? cand_sum : 0.0f;
            uint32_t p_end = k_lim;
            if (has_top_p && tot_k > 0.0f) {
                const float target = top_p * tot_k;
                float psum = 0.0f;
                p_end = 0u;
                while (p_end < k_lim) {
                    psum += sm.s_cand_v[p_end];
                    ++p_end;
                    if (psum >= target) break;
                }
                tot_f = psum;
            }
            if (!(tot_f > 0.0f)) {
                sm.s_out_tok = sm.s_cand_i[0];
            } else {
                const float tgt = u * tot_f;
                float cdf = 0.0f;
                uint32_t picked = sm.s_cand_i[0];
                for (uint32_t c = 0u; c < p_end; ++c) {
                    cdf += sm.s_cand_v[c];
                    picked = sm.s_cand_i[c];
                    if (cdf >= tgt) break;
                }
                sm.s_out_tok = picked;
            }
        }
    }
    __syncthreads();
    if (sm.s_win_tid != 0u) {
        *out_tok = sm.s_out_tok;
        return true;
    }
    return false;
}

template <bool ApplySoftcapSanitize = true, typename SmemPtrT = Hix2SampleSmem*>
__device__ __forceinline__ uint32_t hix2_sample_logits_block256(
    G_PTR(float) logits,
    uint32_t n,
    float sc,
    float temperature,
    float top_p,
    uint32_t top_k,
    float rand_u01,
    uint32_t tid,
    SmemPtrT sm_ptr) {
    auto& sm = *sm_ptr;
    if (n == 0u) return 0u;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Pass 1: optional softcap + sanitize NaN + find global min, max, argmax
    float bv = -1.0e30f;
    float mv = 1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < n; i += 256u) {
        float v = logits[i];
        if constexpr (ApplySoftcapSanitize) {
            if (isnan(v)) {
                v = -1.0e30f;
                logits[i] = v;
            } else if (sc > 0.0f) {
                v = tanhf(v / sc) * sc;
                logits[i] = v;
            }
        }
        if (v < mv) mv = v;
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_sample_wave_reduce_step<16>(bv, bi, mv);
    hix2_sample_wave_reduce_step<8>(bv, bi, mv);
    hix2_sample_wave_reduce_step<4>(bv, bi, mv);
    hix2_sample_wave_reduce_step<2>(bv, bi, mv);
    hix2_sample_wave_reduce_step<1>(bv, bi, mv);
    if (lane == 0u) {
        sm.s_wval[wave] = bv;
        sm.s_widx[wave] = bi;
        sm.s_cnt[wave] = __builtin_bit_cast(uint32_t, mv);
    }
    __syncthreads();
    if (tid == 0u) {
        float gb = sm.s_wval[0];
        uint32_t gi = sm.s_widx[0];
        float gm = __builtin_bit_cast(float, sm.s_cnt[0]);
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float ov = sm.s_wval[w];
            const uint32_t oi = sm.s_widx[w];
            if (ov > gb || (ov == gb && oi < gi)) {
                gb = ov;
                gi = oi;
            }
            gm = fminf(gm, __builtin_bit_cast(float, sm.s_cnt[w]));
        }
        sm.s_wval[0] = gb;
        sm.s_widx[0] = gi;
        sm.s_cnt[0] = __builtin_bit_cast(uint32_t, gm);
    }
    __syncthreads();
    const float g_max = sm.s_wval[0];
    const uint32_t argmax_i = sm.s_widx[0];
    if (temperature <= 0.0f || top_k == 1u) {
        __syncthreads();
        return argmax_i;
    }
    const float g_min = __builtin_bit_cast(float, sm.s_cnt[0]);
    const float inv_t = 1.0f / temperature;
    const float u = (rand_u01 < 0.0f) ? 0.0f : ((rand_u01 >= 1.0f) ? 0.99999994f : rand_u01);
    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);

    float tot_all = 0.0f;
    if (top_k == 0u) {
        float sum_all = 0.0f;
        for (uint32_t i = tid; i < n; i += 256u) {
            sum_all += expf((logits[i] - g_max) * inv_t);
        }
        tot_all = hix2_block_sum_256_f32(sum_all, sm.s_wval);
        __syncthreads();
        if (!(tot_all > 0.0f)) {
            return argmax_i;
        }
    }

    // Exact 4-pass MSB radix select for top-k (or k=1024 probe when top_k==0 & has_top_p)
    const bool try_lds = (top_k > 0u && top_k <= 1024u) || (top_k == 0u && has_top_p);
    const uint32_t probe_k = (top_k > 0u) ? top_k : ((n < 1024u) ? n : 1024u);
    float l_thr = g_min - 1.0f;
    if ((top_k > 0u && top_k < n) || (top_k == 0u && has_top_p)) {
        const uint32_t thresh = hix2_radix_select_u32_256(
            [logits](uint32_t i) { return hix2_float_to_ordered_u32(logits[i]); },
            n, probe_k, tid, sm.s_cnt, &sm.s_prefix_ok, &sm.s_thresh);
        l_thr = hix2_ordered_u32_to_float(thresh);
    }

    // LDS fast path: exact top_k <= 1024, OR top_k == 0 when top-1024 covers top_p nucleus
    if (try_lds) {
        if (tid == 0u) sm.s_cand_n = 0u;
        __syncthreads();
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = logits[i];
            if (v >= l_thr) {
                const uint32_t pos = atomicAdd(&sm.s_cand_n, 1u);
                if (pos < 1024u) {
                    sm.s_cand_v[pos] = v;
                    sm.s_cand_i[pos] = i;
                }
            }
        }
        __syncthreads();
        uint32_t picked = 0u;
        if (hix2_sample_lds_cands_256(sm_ptr, sm.s_cand_n, g_max, inv_t, top_k, top_p, u, tot_all, tid, &picked)) {
            return picked;
        }
    }

    // Fallback global path (top_k > 1024, top_k == 0 with top_p >= 1, or nucleus > 1024 tokens)
    float tot_k = tot_all;
    float lo = g_min - 1.0f;
    float hi = g_max;
    if (top_k > 0u) {
        float sum_k = 0.0f;
        for (uint32_t i = tid; i < n; i += 256u) {
            const float v = logits[i];
            if (v >= l_thr) {
                sum_k += expf((v - g_max) * inv_t);
            }
        }
        tot_k = hix2_block_sum_256_f32(sum_k, sm.s_wval);
        __syncthreads();
        lo = l_thr;
    }

    if (has_top_p && tot_k > 0.0f) {
        const float target_sum = top_p * tot_k;
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            float partial = 0.0f;
            for (uint32_t i = tid; i < n; i += 256u) {
                const float v = logits[i];
                if (v >= mid) partial += expf((v - g_max) * inv_t);
            }
            const float psum = hix2_block_sum_256_f32(partial, sm.s_wval);
            if (psum >= target_sum) {
                lo = mid;
            } else {
                hi = mid;
            }
            __syncthreads();
        }
        l_thr = lo;
    } else if (top_k == 0u) {
        l_thr = g_min - 1.0f;
    }
    if (tid == 0u) sm.s_thr = l_thr;
    __syncthreads();
    const float final_thr = sm.s_thr;

    float my_w = 0.0f;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v >= final_thr) my_w += expf((v - g_max) * inv_t);
    }
    reinterpret_cast<float*>(sm.s_cnt)[tid] = my_w;
    __syncthreads();
    if (tid == 0u) {
        float* ps_arr = reinterpret_cast<float*>(sm.s_cnt);
        float acc = 0.0f;
        for (uint32_t t = 0u; t < 256u; ++t) {
            acc += ps_arr[t];
            ps_arr[t] = acc;
        }
        const float tot_f = acc;
        const float tgt = u * tot_f;
        uint32_t wtid = 255u;
        for (uint32_t t = 0u; t < 256u; ++t) {
            if (ps_arr[t] >= tgt && (ps_arr[t] > (t == 0u ? 0.0f : ps_arr[t - 1u]))) {
                wtid = t;
                break;
            }
        }
        sm.s_win_tid = wtid;
        sm.s_out_tok = argmax_i;
    }
    __syncthreads();

    if (tid == sm.s_win_tid) {
        const float* ps_arr = reinterpret_cast<const float*>(sm.s_cnt);
        const float tot_f = ps_arr[255];
        if (tot_f > 0.0f) {
            const float tgt = u * tot_f;
            float cdf = (tid == 0u) ? 0.0f : ps_arr[tid - 1u];
            uint32_t picked = argmax_i;
            for (uint32_t i = tid; i < n; i += 256u) {
                const float v = logits[i];
                if (v >= final_thr) {
                    cdf += expf((v - g_max) * inv_t);
                    picked = i;
                    if (cdf >= tgt) break;
                }
            }
            sm.s_out_tok = picked;
        }
    }
    __syncthreads();
    return sm.s_out_tok;
}

struct Hix2SamplePartSmem {
    uint32_t s_cnt[256];
    float s_wval[8];
    uint32_t s_widx[8];
    uint32_t s_prefix_ok;
    uint32_t s_thresh;
    uint32_t s_gt_tot;
};

__device__ __forceinline__ void hix2_sample_logits_part_block256(
    G_PTR(float) logits,
    G_PTR(float) part_max,
    G_PTR(uint32_t) part_idx,
    G_PTR(float) part_min,
    G_PTR(float) part_sum,
    G_PTR(float) cand_val,
    G_PTR(uint32_t) cand_idx,
    G_PTR(uint32_t) cand_cnt,
    uint32_t n,
    uint32_t bid,
    uint32_t num_parts,
    float sc,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint32_t k_cap,
    uint32_t tid,
    Hix2SamplePartSmem* sm_ptr) {
    auto& sm = *sm_ptr;
    const uint32_t chunk = (n + num_parts - 1u) / num_parts;
    const uint32_t c0 = bid * chunk;
    const uint32_t c1 = (c0 < n) ? ((c0 + chunk < n) ? (c0 + chunk) : n) : n;
    const uint32_t c_len = (c1 > c0) ? (c1 - c0) : 0u;
    if (c_len == 0u) {
        if (tid == 0u) {
            part_max[bid] = -1.0e30f;
            part_idx[bid] = 0xFFFFFFFFu;
            part_min[bid] = 1.0e30f;
            if (part_sum != nullptr) part_sum[bid] = 0.0f;
            if (cand_cnt != nullptr) cand_cnt[bid] = 0u;
        }
        return;
    }

    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Pass 1: sanitize NaNs + optional softcap in-place + local (max, argmax, min)
    float bv = -1.0e30f;
    float mv = 1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = c0 + tid; i < c1; i += 256u) {
        float v = logits[i];
        if (isnan(v)) {
            v = -1.0e30f;
            logits[i] = v;
        } else if (sc > 0.0f) {
            v = tanhf(v / sc) * sc;
            logits[i] = v;
        }
        if (v < mv) mv = v;
        if (v > bv || (v == bv && i < bi)) {
            bv = v;
            bi = i;
        }
    }
    hix2_sample_wave_reduce_step<16>(bv, bi, mv);
    hix2_sample_wave_reduce_step<8>(bv, bi, mv);
    hix2_sample_wave_reduce_step<4>(bv, bi, mv);
    hix2_sample_wave_reduce_step<2>(bv, bi, mv);
    hix2_sample_wave_reduce_step<1>(bv, bi, mv);
    if (lane == 0u) {
        sm.s_wval[wave] = bv;
        sm.s_widx[wave] = bi;
        sm.s_cnt[wave] = __builtin_bit_cast(uint32_t, mv);
    }
    __syncthreads();
    if (tid == 0u) {
        float gb = sm.s_wval[0];
        uint32_t gi = sm.s_widx[0];
        float gm = __builtin_bit_cast(float, sm.s_cnt[0]);
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float ov = sm.s_wval[w];
            const uint32_t oi = sm.s_widx[w];
            if (ov > gb || (ov == gb && oi < gi)) {
                gb = ov;
                gi = oi;
            }
            gm = fminf(gm, __builtin_bit_cast(float, sm.s_cnt[w]));
        }
        sm.s_wval[0] = gb;
        part_max[bid] = gb;
        part_idx[bid] = gi;
        part_min[bid] = gm;
    }
    __syncthreads();

    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    const uint32_t eff_k_cap = (k_cap < HIX2_SAMPLE_PART_MAX_K) ? k_cap : HIX2_SAMPLE_PART_MAX_K;
    const bool emit_top_k = (top_k > 0u && top_k <= eff_k_cap);
    const bool emit_top_p = (top_k == 0u && has_top_p && eff_k_cap > 0u);
    if (temperature <= 0.0f || top_k == 1u || (!emit_top_k && !emit_top_p) ||
        cand_val == nullptr || cand_idx == nullptr || cand_cnt == nullptr) {
        if (tid == 0u) {
            if (part_sum != nullptr) part_sum[bid] = 0.0f;
            if (cand_cnt != nullptr) cand_cnt[bid] = 0u;
        }
        return;
    }

    const float l_max = sm.s_wval[0];
    if (emit_top_p && part_sum != nullptr) {
        const float inv_t = 1.0f / temperature;
        float sum_all = 0.0f;
        for (uint32_t i = c0 + tid; i < c1; i += 256u) {
            sum_all += expf((logits[i] - l_max) * inv_t);
        }
        const float l_sum = hix2_block_sum_256_f32(sum_all, sm.s_wval);
        if (tid == 0u) part_sum[bid] = l_sum;
        __syncthreads();
    } else if (tid == 0u && part_sum != nullptr) {
        part_sum[bid] = 0.0f;
    }

    const uint32_t base_out = bid * k_cap;
    const uint32_t target_k = (top_k > 0u) ? top_k : eff_k_cap;
    const uint32_t k_emit = (target_k < c_len) ? target_k : c_len;
    if (k_emit == c_len) {
        for (uint32_t j = tid; j < c_len; j += 256u) {
            cand_val[base_out + j] = logits[c0 + j];
            cand_idx[base_out + j] = c0 + j;
        }
        if (tid == 0u) cand_cnt[bid] = c_len;
        return;
    }

    const uint32_t thresh = hix2_radix_select_u32_256(
        [logits, c0](uint32_t j) { return hix2_float_to_ordered_u32(logits[c0 + j]); },
        c_len, k_emit, tid, sm.s_cnt, &sm.s_prefix_ok, &sm.s_thresh);
    const float l_thr = hix2_ordered_u32_to_float(thresh);

    // Count strictly-greater elements via deterministic prefix scan and emit them.
    if (tid == 0u) sm.s_gt_tot = 0u;
    __syncthreads();
    uint32_t gt_emitted = 0u;
    for (uint32_t base = c0; base < c1; base += 256u) {
        const uint32_t i = base + tid;
        const bool is_gt = (i < c1) && (logits[i] > l_thr);
        uint32_t step_tot = 0u;
        const uint32_t rank = hix2_block256_exc_scan_u32(is_gt ? 1u : 0u, tid, sm.s_cnt, &step_tot);
        if (is_gt) {
            const uint32_t slot = gt_emitted + rank;
            if (slot < k_emit) {
                cand_val[base_out + slot] = logits[i];
                cand_idx[base_out + slot] = i;
            }
        }
        gt_emitted += step_tot;
        __syncthreads();
    }

    // Deterministic lowest-index tie-breaking for logits[i] == l_thr.
    const uint32_t need_eq = (gt_emitted < k_emit) ? (k_emit - gt_emitted) : 0u;
    uint32_t eq_emitted = 0u;
    for (uint32_t base = c0; base < c1 && eq_emitted < need_eq; base += 256u) {
        const uint32_t i = base + tid;
        const bool is_eq = (i < c1) && (logits[i] == l_thr);
        uint32_t step_tot = 0u;
        const uint32_t rank = hix2_block256_exc_scan_u32(is_eq ? 1u : 0u, tid, sm.s_cnt, &step_tot);
        if (is_eq && (eq_emitted + rank) < need_eq) {
            const uint32_t slot = gt_emitted + eq_emitted + rank;
            if (slot < k_emit) {
                cand_val[base_out + slot] = logits[i];
                cand_idx[base_out + slot] = i;
            }
        }
        eq_emitted += step_tot;
        __syncthreads();
    }
    if (tid == 0u) cand_cnt[bid] = k_emit;
}

__device__ __forceinline__ uint32_t hix2_sample_logits_final_block256(
    G_PTR(float) logits,
    G_CPTR(float) part_max,
    G_CPTR(uint32_t) part_idx,
    G_CPTR(float) part_min,
    G_CPTR(float) part_sum,
    G_CPTR(float) cand_val,
    G_CPTR(uint32_t) cand_idx,
    G_CPTR(uint32_t) cand_cnt,
    uint32_t n,
    uint32_t num_parts,
    uint32_t top_k,
    uint32_t k_cap,
    float temperature,
    float top_p,
    float rand_u01,
    uint32_t tid,
    Hix2SampleSmem* sm_ptr) {
    (void)part_min;
    auto& sm = *sm_ptr;
    if (n == 0u || num_parts == 0u) return 0u;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    // Reduce (g_max, argmax_i) across Stage-1 parts.
    float bv = -1.0e30f;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t p = tid; p < num_parts; p += 256u) {
        const float v = part_max[p];
        const uint32_t idx = part_idx[p];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    hix2_argmax_step<16>(bv, bi);
    hix2_argmax_step<8>(bv, bi);
    hix2_argmax_step<4>(bv, bi);
    hix2_argmax_step<2>(bv, bi);
    hix2_argmax_step<1>(bv, bi);
    if (lane == 0u) {
        sm.s_wval[wave] = bv;
        sm.s_widx[wave] = bi;
    }
    __syncthreads();
    if (tid == 0u) {
        float gb = sm.s_wval[0];
        uint32_t gi = sm.s_widx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            const float ov = sm.s_wval[w];
            const uint32_t oi = sm.s_widx[w];
            if (ov > gb || (ov == gb && oi < gi)) {
                gb = ov;
                gi = oi;
            }
        }
        sm.s_wval[0] = gb;
        sm.s_widx[0] = gi;
    }
    __syncthreads();
    const float g_max = sm.s_wval[0];
    const uint32_t argmax_i = sm.s_widx[0];
    if (temperature <= 0.0f || top_k == 1u) {
        return argmax_i;
    }

    const float inv_t = 1.0f / temperature;
    const float u = (rand_u01 < 0.0f) ? 0.0f : ((rand_u01 >= 1.0f) ? 0.99999994f : rand_u01);
    const bool has_top_p = (top_p > 0.0f && top_p < 1.0f);
    const uint32_t eff_k_cap = (k_cap < HIX2_SAMPLE_PART_MAX_K) ? k_cap : HIX2_SAMPLE_PART_MAX_K;
    const bool have_cands = (eff_k_cap > 0u && cand_val != nullptr && cand_idx != nullptr && cand_cnt != nullptr);
    const uint32_t n_total = num_parts * k_cap;

    // Fast exact top_k path (0 < top_k <= k_cap): never reads logits_va.
    if (have_cands && top_k > 0u && top_k <= eff_k_cap) {
        uint32_t m_all_local = 0u;
        for (uint32_t p = tid; p < num_parts; p += 256u) {
            const uint32_t c = cand_cnt[p];
            m_all_local += (c < eff_k_cap) ? c : eff_k_cap;
        }
        uint32_t m_all = 0u;
        (void)hix2_block256_exc_scan_u32(m_all_local, tid, sm.s_cnt, &m_all);
        if (m_all == 0u) return argmax_i;

        float g_thr = -1.0e30f;
        const bool need_select = (m_all > top_k);
        if (need_select) {
            const uint32_t thresh = hix2_radix_select_u32_256(
                [cand_val, cand_cnt, k_cap, eff_k_cap](uint32_t idx) {
                    const uint32_t p = idx / k_cap;
                    const uint32_t j = idx - p * k_cap;
                    const uint32_t c = cand_cnt[p];
                    const uint32_t lim = (c < eff_k_cap) ? c : eff_k_cap;
                    return (j < lim) ? hix2_float_to_ordered_u32(cand_val[idx]) : 0u;
                },
                n_total, top_k, tid, sm.s_cnt, &sm.s_prefix_ok, &sm.s_thresh);
            g_thr = hix2_ordered_u32_to_float(thresh);
        }

        if (tid == 0u) sm.s_cand_n = 0u;
        __syncthreads();
        for (uint32_t idx = tid; idx < n_total; idx += 256u) {
            const uint32_t p = idx / k_cap;
            const uint32_t j = idx - p * k_cap;
            const uint32_t c = cand_cnt[p];
            const uint32_t lim = (c < eff_k_cap) ? c : eff_k_cap;
            if (j < lim) {
                const float v = cand_val[idx];
                if (!need_select || v >= g_thr) {
                    const uint32_t pos = atomicAdd(&sm.s_cand_n, 1u);
                    if (pos < 1024u) {
                        sm.s_cand_v[pos] = v;
                        sm.s_cand_i[pos] = cand_idx[idx];
                    }
                }
            }
        }
        __syncthreads();
        uint32_t picked = 0u;
        if (hix2_sample_lds_cands_256(sm_ptr, sm.s_cand_n, g_max, inv_t, top_k, top_p, u, 0.0f, tid, &picked)) {
            return picked;
        }
    }

    // Fast exact nucleus path (top_k == 0 && 0 < top_p < 1):
    // provably exact iff sum_{v > global_lb} w(v) >= top_p * tot_all (with f32 rounding guard).
    if (have_cands && top_k == 0u && has_top_p && part_sum != nullptr) {
        float sum_local = 0.0f;
        for (uint32_t p = tid; p < num_parts; p += 256u) {
            sum_local += part_sum[p] * expf((part_max[p] - g_max) * inv_t);
        }
        const float tot_all = hix2_block_sum_256_f32(sum_local, sm.s_wval);
        __syncthreads();
        if (!(tot_all > 0.0f)) return argmax_i;

        const uint32_t chunk = (n + num_parts - 1u) / num_parts;
        float lb_local = -3.402823466e+38f;
        for (uint32_t p = tid; p < num_parts; p += 256u) {
            const uint32_t c0 = p * chunk;
            const uint32_t c1 = (c0 < n) ? ((c0 + chunk < n) ? (c0 + chunk) : n) : n;
            const uint32_t c_len = (c1 > c0) ? (c1 - c0) : 0u;
            const uint32_t c = cand_cnt[p];
            if (c_len > eff_k_cap && c == eff_k_cap) {
                const uint32_t base = p * k_cap;
                float cmin = cand_val[base];
                for (uint32_t j = 1u; j < eff_k_cap; ++j) {
                    const float cv = cand_val[base + j];
                    if (cv < cmin) cmin = cv;
                }
                if (cmin > lb_local) lb_local = cmin;
            }
        }
        lb_local = fmaxf(lb_local, hix2_shfl_xor_f32<16>(lb_local));
        lb_local = fmaxf(lb_local, hix2_shfl_xor_f32<8>(lb_local));
        lb_local = fmaxf(lb_local, hix2_shfl_xor_f32<4>(lb_local));
        lb_local = fmaxf(lb_local, hix2_shfl_xor_f32<2>(lb_local));
        lb_local = fmaxf(lb_local, hix2_shfl_xor_f32<1>(lb_local));
        if (lane == 0u) sm.s_wval[wave] = lb_local;
        __syncthreads();
        if (tid == 0u) {
            float glb = sm.s_wval[0];
            for (uint32_t w = 1u; w < 8u; ++w) glb = fmaxf(glb, sm.s_wval[w]);
            sm.s_thr = glb;
            sm.s_cand_n = 0u;
        }
        __syncthreads();
        const float global_lb = sm.s_thr;

        float strict_w_local = 0.0f;
        for (uint32_t idx = tid; idx < n_total; idx += 256u) {
            const uint32_t p = idx / k_cap;
            const uint32_t j = idx - p * k_cap;
            const uint32_t c = cand_cnt[p];
            const uint32_t lim = (c < eff_k_cap) ? c : eff_k_cap;
            if (j < lim) {
                const float v = cand_val[idx];
                if (v > global_lb) {
                    strict_w_local += expf((v - g_max) * inv_t);
                    const uint32_t pos = atomicAdd(&sm.s_cand_n, 1u);
                    if (pos < 1024u) {
                        sm.s_cand_v[pos] = v;
                        sm.s_cand_i[pos] = cand_idx[idx];
                    }
                }
            }
        }
        const float strict_w = hix2_block_sum_256_f32(strict_w_local, sm.s_wval);
        __syncthreads();
        if (sm.s_cand_n > 0u && sm.s_cand_n <= 1024u && strict_w >= top_p * tot_all * (1.0f + 1.0e-5f)) {
            uint32_t picked = 0u;
            if (hix2_sample_lds_cands_256(sm_ptr, sm.s_cand_n, g_max, inv_t, 0u, top_p, u, tot_all, tid, &picked)) {
                return picked;
            }
        }
    }

    // Exact full-vocab fallback (top_k > k_cap, top_k == 0 with top_p >= 1, or nucleus crosses global_lb).
    // Softcap + NaN sanitize already applied in Stage 1.
    return hix2_sample_logits_block256<false>(
        logits, n, 0.0f, temperature, top_p, top_k, rand_u01, tid, sm_ptr);
}

__device__ __forceinline__ uint32_t hix2_mega_sample_logits_ni(
    G_PTR(float) logits,
    uint32_t n,
    float temperature,
    float top_p,
    uint32_t top_k,
    float rand_u01,
    Hix2SampleSmem* sm) {
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    asm volatile("" : "+v"(tid));
    return hix2_sample_logits_block256<false>(
        logits, n, 0.0f, temperature, top_p, top_k, rand_u01,
        tid, sm);
}
