// HIX2-KIR-METAL: DeepSeek-V4.1 Sparse MLA (YaRN tail RoPE, SWA Window, 2:1 Compressor, Indexer Top-K, Sparse Attention)
#include "../common/hix2_metal_common.h"

static inline float ds41_rope_freq(
    uint32_t i,
    float theta,
    uint32_t orig_max_pos,
    float factor,
    float beta_fast,
    float beta_slow,
    bool compressed) {
    const float exponent = float(2u * i) / 64.0f;
    float freq = pow(theta, -exponent);
    if (compressed && orig_max_pos > 0u) {
        const float pi = 3.14159265358979323846f;
        const float ltheta = log(theta);
        const float lorig = log(float(orig_max_pos) / (beta_fast * 2.0f * pi));
        const float hiorig = log(float(orig_max_pos) / (beta_slow * 2.0f * pi));
        const float low = max(floor(64.0f * lorig / (2.0f * ltheta)), 0.0f);
        const float high = min(ceil(64.0f * hiorig / (2.0f * ltheta)), 63.0f);
        const float ramp = clamp((float(i) - low) / max(high - low, 1.0e-3f), 0.0f, 1.0f);
        const float smooth = 1.0f - ramp;
        freq = (freq / factor) * (1.0f - smooth) + freq * smooth;
    }
    return freq;
}

// Rotates last rope_dim (64) elements of every [m, head, head_dim].
// Grid: (n_heads, m_tokens, 1), Block: (32, 1, 1)
kernel void hix2_ds41_rope_partial(
    constant Hix2Ds41RopeArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head = gid.x;
    const uint32_t m = gid.y;
    const uint32_t i = lid.x;
    if (head >= a.n_heads || m >= a.m_tokens || i >= (a.rope_dim >> 1)) return;

    const uint32_t pos = a.start_pos + m * a.pos_stride;
    const float freq = ds41_rope_freq(
        i, a.theta, a.orig_max_pos, a.factor, a.beta_fast, a.beta_slow, a.compressed != 0u);
    const float angle = float(pos) * freq;
    const float c = cos(angle);
    const float s = sin(angle) * ((a.inverse != 0u) ? -1.0f : 1.0f);

    device uint16_t* row = reinterpret_cast<device uint16_t*>(a.x_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    const uint32_t at = a.head_dim - a.rope_dim + 2u * i;
    const float x0 = hix2_h_bits2f(row[at]);
    const float x1 = hix2_h_bits2f(row[at + 1u]);
    row[at] = hix2_f2h_bits(x0 * c - x1 * s);
    row[at + 1u] = hix2_f2h_bits(x0 * s + x1 * c);
}

kernel void hix2_ds41_kv_window_store(
    constant Hix2Ds41KvWindowStoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (m >= a.m_tokens || d >= a.hidden) return;
    const uint32_t slot = (a.start_pos + m) % a.window_cap;
    device const uint16_t* src = reinterpret_cast<device const uint16_t*>(a.kv_va) + uint64_t(m) * a.hidden;
    device uint16_t* dst = reinterpret_cast<device uint16_t*>(a.window_va) + uint64_t(slot) * a.hidden;
    dst[d] = src[d];
}

// 2:1 softmax pooling: kv_pairs[p, 0/1, d] + gate_pairs[p, 0/1, d] -> out[p, d]
kernel void hix2_ds41_compress_pool(
    constant Hix2Ds41CompressPoolArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t p = gid.x;
    const uint32_t d = gid.y * 256u + lid.x;
    if (p >= a.n_pairs || d >= a.hidden) return;
    const uint64_t idx0 = (uint64_t(p) * 2u + 0u) * a.hidden + d;
    const uint64_t idx1 = (uint64_t(p) * 2u + 1u) * a.hidden + d;
    device const uint16_t* kv = reinterpret_cast<device const uint16_t*>(a.kv_pairs_va);
    device const uint16_t* gt = reinterpret_cast<device const uint16_t*>(a.gate_pairs_va);
    const float g0 = hix2_h_bits2f(gt[idx0]);
    const float g1 = hix2_h_bits2f(gt[idx1]);
    const float hi = fmax(g0, g1);
    const float p0 = exp(g0 - hi);
    const float p1 = exp(g1 - hi);
    const float inv_d = 1.0f / (p0 + p1);
    const float v = (hix2_h_bits2f(kv[idx0]) * p0 + hix2_h_bits2f(kv[idx1]) * p1) * inv_d;
    reinterpret_cast<device uint16_t*>(a.out_va)[uint64_t(p) * a.hidden + d] = hix2_f2h_bits(v);
}

// Multi-head indexer scoring: 1 SIMDgroup (32 lanes) per (key_row, token_m).
// Grid: (kv_len_max, m_tokens, 1), Block: (32, 1, 1)
kernel void hix2_ds41_indexer_score(
    constant Hix2Ds41IndexerScoreArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t row = gid.x;
    const uint32_t m = gid.y;
    const uint32_t lane = lid.x;
    if (m >= a.m_tokens) return;

    const uint32_t causal_len = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.kv_len;
    if (row >= a.max_kv_stride) return;
    if (row >= causal_len) {
        if (lane == 0u) reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = -INFINITY;
        return;
    }
    if (a.use_cand_mask != 0u && a.cand_mask_va != 0ull) {
        if (reinterpret_cast<device const uint8_t*>(a.cand_mask_va)[uint64_t(m) * a.max_kv_stride + row] == 0u) {
            if (lane == 0u) reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = -INFINITY;
            return;
        }
    }

    // Load 4 halfs per lane (head_dim == 128 -> 32 * 4 = 128)
    device const uint16_t* k_ptr = reinterpret_cast<device const uint16_t*>(a.k_idx_va) + uint64_t(row) * a.head_dim;
    const uint32_t c0 = lane * 4u;
    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
    if (c0 + 3u < a.head_dim) {
        k0 = hix2_h_bits2f(k_ptr[c0 + 0u]);
        k1 = hix2_h_bits2f(k_ptr[c0 + 1u]);
        k2 = hix2_h_bits2f(k_ptr[c0 + 2u]);
        k3 = hix2_h_bits2f(k_ptr[c0 + 3u]);
    }

    device const uint16_t* q_tok = reinterpret_cast<device const uint16_t*>(a.q_idx_va) +
        uint64_t(m) * a.n_heads * a.head_dim;
    device const uint16_t* w_tok = reinterpret_cast<device const uint16_t*>(a.weights_va) +
        uint64_t(m) * a.n_heads;

    float score = 0.0f;
    for (uint32_t h = 0u; h < a.n_heads; ++h) {
        device const uint16_t* q_hd = q_tok + uint64_t(h) * a.head_dim;
        float dot = 0.0f;
        if (c0 + 3u < a.head_dim) {
            dot = fma(k0, hix2_h_bits2f(q_hd[c0 + 0u]), dot);
            dot = fma(k1, hix2_h_bits2f(q_hd[c0 + 1u]), dot);
            dot = fma(k2, hix2_h_bits2f(q_hd[c0 + 2u]), dot);
            dot = fma(k3, hix2_h_bits2f(q_hd[c0 + 3u]), dot);
        }
        dot = simd_sum(dot);
        if (lane == 0u) {
            const float w = hix2_h_bits2f(w_tok[h]) * a.weight_scale;
            score += fmax(dot, 0.0f) * w;
        }
    }
    if (lane == 0u) {
        reinterpret_cast<device float*>(a.out_scores_va)[uint64_t(m) * a.max_kv_stride + row] = score;
    }
}

// Fast exact top-k selection per token using parallel threshold binary search + gather + ascending sort.
// Also populates candidate block mask (`cand_mask_va`) on candidate_source_layer if `candidate_blocks > 0`.
// Grid: (m_tokens, 1, 1), Block: (256, 1, 1)
kernel void hix2_ds41_indexer_topk(
    constant Hix2Ds41IndexerTopkArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t m = gid.x;
    if (m >= a.m_tokens) return;
    const uint32_t tid = lid.x;
    device const float* sc = reinterpret_cast<device const float*>(a.scores_va) + uint64_t(m) * a.score_stride;
    device int32_t* out_idx = reinterpret_cast<device int32_t*>(a.out_indices_va) + uint64_t(m) * a.topk;

    const uint32_t count = (a.ratio > 0u) ? ((a.start_pos + m + 1u) / a.ratio) : a.fixed_kv_len;
    const uint32_t k_sel = min(count, a.topk);

    // Optional candidate blocks update (block_size = 8, always include last block)
    threadgroup float s_red[8];
    threadgroup uint32_t s_cnt[8];
    threadgroup float s_lo, s_hi;
    threadgroup uint32_t s_emit;

    if (a.candidate_blocks > 0u && a.out_cand_va != 0ull && count > 0u) {
        device uint8_t* cand = reinterpret_cast<device uint8_t*>(a.out_cand_va) + uint64_t(m) * a.score_stride;
        const uint32_t nblocks = (count + a.block_size - 1u) / a.block_size;
        for (uint32_t i = tid; i < count; i += 256u) cand[i] = 0u;
        // Reuse threshold binary search over block maxes
        float b_lo = INFINITY, b_hi = -INFINITY;
        for (uint32_t b = tid; b < nblocks; b += 256u) {
            float mx = -INFINITY;
            if (b + 1u == nblocks) mx = 1.0e30f; // always include last block
            else {
                const uint32_t r1 = min((b + 1u) * a.block_size, count);
                for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
            }
            if (isfinite(mx)) { b_lo = fmin(b_lo, mx); b_hi = fmax(b_hi, mx); }
        }
        b_lo = simd_min(b_lo); b_hi = simd_max(b_hi);
        if ((tid & 31u) == 0u) { s_red[tid >> 5] = b_lo; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mn = INFINITY;
            for (uint32_t w = 0u; w < 8u; ++w) mn = fmin(mn, s_red[w]);
            s_lo = mn;
        }
        if ((tid & 31u) == 0u) { s_red[tid >> 5] = b_hi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float mx = -INFINITY;
            for (uint32_t w = 0u; w < 8u; ++w) mx = fmax(mx, s_red[w]);
            s_hi = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint32_t target_b = min(nblocks, a.candidate_blocks);
        if (nblocks <= target_b) {
            for (uint32_t i = tid; i < count; i += 256u) cand[i] = 1u;
        } else {
            for (int it = 0; it < 30; ++it) {
                const float mid = 0.5f * (s_lo + s_hi);
                uint32_t cnt = 0u;
                for (uint32_t b = tid; b < nblocks; b += 256u) {
                    float mx = (b + 1u == nblocks) ? 1.0e30f : -INFINITY;
                    if (b + 1u != nblocks) {
                        const uint32_t r1 = min((b + 1u) * a.block_size, count);
                        for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                    }
                    if (mx >= mid) ++cnt;
                }
                cnt = simd_sum(cnt);
                if ((tid & 31u) == 0u) s_cnt[tid >> 5] = cnt;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint32_t tot = 0u;
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
                    if (tot >= target_b) s_lo = mid; else s_hi = mid;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Mark > s_hi then ties == s_hi sequentially in chunked order
            if (tid == 0u) s_emit = 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float thresh = s_lo;
            for (uint32_t b = tid; b < nblocks; b += 256u) {
                float mx = (b + 1u == nblocks) ? 1.0e30f : -INFINITY;
                if (b + 1u != nblocks) {
                    const uint32_t r1 = min((b + 1u) * a.block_size, count);
                    for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                }
                if (mx > thresh) {
                    const uint32_t old = atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&s_emit), 1u, memory_order_relaxed);
                    if (old < target_b) {
                        const uint32_t r1 = min((b + 1u) * a.block_size, count);
                        for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u && s_emit < target_b) {
                for (uint32_t b = 0u; b < nblocks && s_emit < target_b; ++b) {
                    float mx = (b + 1u == nblocks) ? 1.0e30f : -INFINITY;
                    if (b + 1u != nblocks) {
                        const uint32_t r1 = min((b + 1u) * a.block_size, count);
                        for (uint32_t r = b * a.block_size; r < r1; ++r) mx = fmax(mx, sc[r]);
                    }
                    if (mx == thresh) {
                        const uint32_t r1 = min((b + 1u) * a.block_size, count);
                        for (uint32_t r = b * a.block_size; r < r1; ++r) cand[r] = 1u;
                        ++s_emit;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint32_t i = tid; i < a.topk; i += 256u) out_idx[i] = (i < k_sel) ? int32_t(i) : -1;
    if (k_sel == 0u || count <= a.topk) return;

    // Select exact k_sel elements from sc[0..count-1] using parallel binary search on score threshold
    float v_lo = INFINITY, v_hi = -INFINITY;
    for (uint32_t r = tid; r < count; r += 256u) {
        const float v = sc[r];
        if (isfinite(v)) { v_lo = fmin(v_lo, v); v_hi = fmax(v_hi, v); }
    }
    v_lo = simd_min(v_lo); v_hi = simd_max(v_hi);
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v_lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mn = INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) mn = fmin(mn, s_red[w]);
        s_lo = mn;
    }
    if ((tid & 31u) == 0u) s_red[tid >> 5] = v_hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) mx = fmax(mx, s_red[w]);
        s_hi = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int it = 0; it < 32; ++it) {
        const float mid = 0.5f * (s_lo + s_hi);
        uint32_t cnt = 0u;
        for (uint32_t r = tid; r < count; r += 256u) {
            if (sc[r] >= mid) ++cnt;
        }
        cnt = simd_sum(cnt);
        if ((tid & 31u) == 0u) s_cnt[tid >> 5] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint32_t tot = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) tot += s_cnt[w];
            if (tot >= k_sel) s_lo = mid; else s_hi = mid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) s_emit = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float thresh = s_lo;
    for (uint32_t r = tid; r < count; r += 256u) {
        if (sc[r] > thresh) {
            const uint32_t slot = atomic_fetch_add_explicit(reinterpret_cast<threadgroup atomic_uint*>(&s_emit), 1u, memory_order_relaxed);
            if (slot < k_sel) out_idx[slot] = int32_t(r);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        for (uint32_t r = 0u; r < count && s_emit < k_sel; ++r) {
            if (sc[r] >= thresh && sc[r] <= thresh) {
                out_idx[s_emit++] = int32_t(r);
            }
        }
        // Fallback fill if floating tie rounding left slots
        for (uint32_t r = 0u; r < count && s_emit < k_sel; ++r) {
            if (!isfinite(sc[r])) out_idx[s_emit++] = int32_t(r);
        }
        // Insertion/shell sort ascending (k_sel <= 512)
        for (uint32_t gap = k_sel >> 1; gap > 0u; gap >>= 1) {
            for (uint32_t i = gap; i < k_sel; ++i) {
                const int32_t key = out_idx[i];
                uint32_t j = i;
                while (j >= gap && out_idx[j - gap] > key) {
                    out_idx[j] = out_idx[j - gap];
                    j -= gap;
                }
                out_idx[j] = key;
            }
        }
    }
}

// Sparse MLA Attention: 128 threads (4 SIMDgroups) per (head, token_m).
// Attends to causal SWA window (<=128) + selected compressed rows (<=512) + per-head attn_sink.
// Grid: (n_heads, m_tokens, 1), Block: (128, 1, 1)
kernel void hix2_ds41_sparse_mla(
    constant Hix2Ds41SparseMlaArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t head = gid.x;
    const uint32_t m = gid.y;
    if (head >= a.n_heads || m >= a.m_tokens) return;

    const uint32_t tid = lid.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t d0 = tid * 4u; // 128 * 4 = 512

    device const uint16_t* q_ptr = reinterpret_cast<device const uint16_t*>(a.q_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    float qv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (d0 + 3u < a.head_dim) {
        qv[0] = hix2_h_bits2f(q_ptr[d0 + 0u]);
        qv[1] = hix2_h_bits2f(q_ptr[d0 + 1u]);
        qv[2] = hix2_h_bits2f(q_ptr[d0 + 2u]);
        qv[3] = hix2_h_bits2f(q_ptr[d0 + 3u]);
    }

    threadgroup float s_red[4];
    float high = -1.0e30f;
    float denom = 0.0f;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = min(cur_pos + 1u, a.window_cap);
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    device const uint16_t* win_ptr = reinterpret_cast<device const uint16_t*>(a.window_va);
    device const uint16_t* rec_ptr = reinterpret_cast<device const uint16_t*>(a.recent_kv_va);
    device const uint16_t* main_ptr = reinterpret_cast<device const uint16_t*>(a.main_kv_va);
    device const int32_t* sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<device const int32_t*>(a.selected_va) + uint64_t(m) * a.selected_stride) : nullptr;
    const uint32_t sel_count = (a.ratio > 0u && sel_ptr != nullptr)
        ? min((cur_pos + 1u) / a.ratio, a.selected_k) : 0u;
    const uint32_t total_keys = swa_count + sel_count;

    for (uint32_t k_idx = 0u; k_idx < total_keys; ++k_idx) {
        device const uint16_t* key_row = nullptr;
        if (k_idx < swa_count) {
            const uint32_t kpos = swa_first + k_idx;
            if (a.prefill_kv_len > 0u && kpos >= a.start_pos) {
                key_row = rec_ptr + uint64_t(kpos - a.start_pos) * a.head_dim;
            } else {
                key_row = win_ptr + uint64_t(kpos % a.window_cap) * a.head_dim;
            }
        } else {
            const int32_t crow = sel_ptr[k_idx - swa_count];
            if (crow >= 0 && main_ptr != nullptr) {
                key_row = main_ptr + uint64_t(uint32_t(crow)) * a.head_dim;
            }
        }
        if (key_row == nullptr) continue;

        float kv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        float dot = 0.0f;
        if (d0 + 3u < a.head_dim) {
            kv[0] = hix2_h_bits2f(key_row[d0 + 0u]);
            kv[1] = hix2_h_bits2f(key_row[d0 + 1u]);
            kv[2] = hix2_h_bits2f(key_row[d0 + 2u]);
            kv[3] = hix2_h_bits2f(key_row[d0 + 3u]);
            dot = qv[0] * kv[0] + qv[1] * kv[1] + qv[2] * kv[2] + qv[3] * kv[3];
        }
        dot = simd_sum(dot);
        if (lane == 0u) s_red[wave] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float score = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) * a.scale;
        const float next_high = fmax(high, score);
        const float corr = exp(high - next_high);
        const float p = exp(score - next_high);
        denom = denom * corr + p;
        high = next_high;
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fma(p, kv[j], acc[j] * corr);
    }

    const float sink_val = reinterpret_cast<device const float*>(a.sink_va)[head];
    denom += exp(sink_val - high);
    const float inv_denom = 1.0f / denom;

    device uint16_t* out_row = reinterpret_cast<device uint16_t*>(a.out_va) +
        (uint64_t(m) * a.n_heads + head) * a.head_dim;
    if (d0 + 3u < a.head_dim) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) out_row[d0 + j] = hix2_f2h_bits(acc[j] * inv_denom);
    }
}

kernel void hix2_ds41_copy_rows(
    constant Hix2Ds41CopyRowsArgs& a [[buffer(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
    const uint32_t i = gid.x * 256u + lid.x;
    if (i >= a.n_elems) return;
    reinterpret_cast<device uint16_t*>(a.dst_va)[i] = reinterpret_cast<device const uint16_t*>(a.src_va)[i];
}
