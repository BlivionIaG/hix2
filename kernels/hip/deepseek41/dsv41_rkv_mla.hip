// DeepSeek-V4.1 Sparse MLA with HI2-KV Rotated Compressed KV Cache (hi2-8b/6b/5b/4b).
//
// Strictly address_space(1) global pointers (zero flat_* ops), zero raw arch #ifdefs,
// zero LDS, zero scratch, Wave32 in-register FWHT-32 reusing hix2_kir_rkv.h verbatim.
//
// Record layout per compressed row (16B-aligned, k_pe ALWAYS exact FP16):
//   [HI2-KV rotated c_kv (c_dim = head_dim - rope_dim)] [pad to 16B] [exact FP16 k_pe (rope_dim * 2)]
//
// Orthogonality + linearity optimization in hix2_ds41_sparse_mla_rkv:
//   - Phase 1 (exact FP16 rolling window >= 32): accumulates in unrotated basis.
//   - One-time forward FWHT-32 on Q[0..c_dim) and acc[0..c_dim) before Phase 2.
//   - Phase 2 (compressed rows): dots & accumulates directly in the rotated basis
//     (zero per-key FWHT butterflies!). Rare sink rows (< sink_rows) read exact FP16
//     from sink_kv_va and forward-rotate on the fly for split_k-invariant exactness.
//   - One-time inverse FWHT-32 on acc[0..c_dim) before writing partial_o_va / out_va
//     (compatible with existing hix2_ds41_sparse_mla_splitk_reduce unmodified).

#include "deepseek41/hix2_deepseek41_abi.h"
#include "hix2_kir_rkv.h"

namespace {

constexpr uint32_t kRkvMaxGroups = 16u; // up to head_dim = 512 (16 * 32)
constexpr uint32_t kRkvMaxSinkRows = 4u;

__device__ __forceinline__ float rkv_exp_f32(float x) {
    return exp2f(x * 1.4426950408889634f);
}

__device__ __forceinline__ uint32_t rkv_mla_k_pe_off(uint32_t kv_mode, uint32_t c_dim) {
    const uint32_t c_bytes = hix2_kir::rkv_record_bytes(kv_mode, c_dim);
    return (c_bytes + 15u) & ~15u;
}

__device__ __forceinline__ bool rkv_mla_valid_geom(uint32_t head_dim, uint32_t rope_dim, uint32_t kv_mode) {
    if (head_dim == 0u || head_dim > 512u || rope_dim >= head_dim) return false;
    const uint32_t c_dim = head_dim - rope_dim;
    if ((c_dim & 63u) != 0u || (rope_dim & 31u) != 0u) return false;
    const uint32_t bits = hix2_kir::rkv_mode_bits(kv_mode);
    return (bits == 8u || bits == 6u || bits == 5u || bits == 4u);
}

} // namespace

// Quantize compressed FP16 MLA rows into HI2-KV records (keeping k_pe exact FP16)
// and copy rows [0..3] verbatim into sink_f16_va (S4 exact FP16 protection).
// Grid: (n_rows, ceil((head_dim / 32) / 8), 1), Block: (256, 1, 1) (8 Wave32 groups/CTA).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_kv_quant_rkv(Hix2Ds41KvQuantRkvArgs a) {
    const uint32_t row = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y * 8u + wave;

    if (row >= a.n_rows || !rkv_mla_valid_geom(a.head_dim, a.rope_dim, a.kv_mode)) return;
    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t pe_grp = a.rope_dim >> 5;
    const uint32_t n_grp = c_grp + pe_grp;
    if (g >= n_grp) return;

    const uint32_t src_stride = (a.src_stride > 0u) ? a.src_stride : a.head_dim;
    const uint32_t k_pe_off = rkv_mla_k_pe_off(a.kv_mode, c_dim);
    const uint32_t min_rb = k_pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;

    const uint64_t src_off = static_cast<uint64_t>(row) * src_stride + g * 32u + lane;
    const uint16_t x_bits = reinterpret_cast<G_CPTR(uint16_t)>(a.src_f16_va)[src_off];

    // S4 exact FP16 protection for compressed rows 0..3.
    const uint32_t logical_row = a.row_start + row;
    if (a.sink_f16_va != 0ull && logical_row < kRkvMaxSinkRows) {
        reinterpret_cast<G_PTR(uint16_t)>(a.sink_f16_va)[
            static_cast<uint64_t>(logical_row) * a.head_dim + g * 32u + lane] = x_bits;
    }

    G_PTR(uint8_t) dst_rec = reinterpret_cast<G_PTR(uint8_t)>(a.dst_rkv_va) +
        static_cast<uint64_t>(row) * row_bytes;
    if (g < c_grp) {
        const float x = hix2_h_bits2f(x_bits);
        const float y = hix2_kir::rkv_fwht32_fwd(x, lane, g);
        hix2_kir::rkv_encode_group32(y, lane, g, c_dim, a.kv_mode, dst_rec);
    } else {
        // Exact untouched FP16 k_pe tail (16B-aligned offset).
        const uint32_t pe_off_elems = (g - c_grp) * 32u + lane;
        reinterpret_cast<G_PTR(uint16_t)>(dst_rec + k_pe_off)[pe_off_elems] = x_bits;
    }
}

// Split-K 8-head MQA Sparse MLA reader for HI2-KV compressed main_kv_va (+ exact FP16 k_pe & S4/W32).
// Grid: (ceil(n_heads / 8), m_tokens, split_k), Block: (256, 1, 1) (1 Wave32 per head).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_sparse_mla_rkv(Hix2Ds41SparseMlaRkvArgs a) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = blockIdx.x * 8u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t sp = blockIdx.z;
    const uint32_t split_k = (a.split_k > 0u) ? a.split_k : 1u;

    if (head >= a.n_heads || m >= a.m_tokens || sp >= split_k) return;
    if (!rkv_mla_valid_geom(a.head_dim, a.rope_dim, a.kv_mode)) return;

    const uint32_t c_dim = a.head_dim - a.rope_dim;
    const uint32_t c_grp = c_dim >> 5;
    const uint32_t n_grp = a.head_dim >> 5;
    const uint32_t k_pe_off = rkv_mla_k_pe_off(a.kv_mode, c_dim);
    const uint32_t min_rb = k_pe_off + a.rope_dim * 2u;
    const uint32_t row_bytes = (a.row_bytes >= min_rb) ? a.row_bytes : min_rb;

    const uint32_t cur_pos = a.start_pos + m;
    const uint32_t swa_count = ((cur_pos + 1u) < a.window_cap) ? (cur_pos + 1u) : a.window_cap;
    const uint32_t swa_first = cur_pos + 1u - swa_count;

    G_CPTR(int32_t) sel_ptr = (a.selected_va != 0ull)
        ? (reinterpret_cast<G_CPTR(int32_t)>(a.selected_va) + static_cast<uint64_t>(m) * a.selected_stride)
        : nullptr;
    const uint32_t sel_avail = (a.ratio > 0u && sel_ptr != nullptr) ? ((cur_pos + 1u) / a.ratio) : 0u;
    const uint32_t sel_count = (sel_avail < a.selected_k) ? sel_avail : a.selected_k;
    const uint32_t total_keys = swa_count + sel_count;

    const uint32_t chunk = (total_keys + split_k - 1u) / split_k;
    const uint32_t k_start = sp * chunk;
    const uint32_t k_end = ((k_start + chunk) < total_keys) ? (k_start + chunk) : total_keys;

    G_CPTR(uint16_t) q_row = reinterpret_cast<G_CPTR(uint16_t)>(a.q_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;

    float q[kRkvMaxGroups];
    float acc[kRkvMaxGroups];
    #pragma unroll
    for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
        q[g] = (g < n_grp) ? hix2_h_bits2f(q_row[g * 32u + lane]) : 0.0f;
        acc[g] = 0.0f;
    }

    float high = -1.0e30f;
    float denom = 0.0f;

    // Phase 1: Exact FP16 sliding window (>= 32 recent tokens).
    const uint32_t swa_lo = (k_start < swa_count) ? k_start : swa_count;
    const uint32_t swa_hi = (k_end < swa_count) ? k_end : swa_count;
    if (swa_lo < swa_hi) {
        G_CPTR(uint16_t) win_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.window_va);
        G_CPTR(uint16_t) rec_ptr = reinterpret_cast<G_CPTR(uint16_t)>(a.recent_kv_va);
        for (uint32_t k_idx = swa_lo; k_idx < swa_hi; ++k_idx) {
            const uint32_t kpos = swa_first + k_idx;
            G_CPTR(uint16_t) k_row = (a.prefill_kv_len > 0u && kpos >= a.start_pos)
                ? (rec_ptr + static_cast<uint64_t>(kpos - a.start_pos) * a.head_dim)
                : (win_ptr + static_cast<uint64_t>(kpos % a.window_cap) * a.head_dim);

            float k_val[kRkvMaxGroups];
            float dot = 0.0f;
            #pragma unroll
            for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
                const float kv = (g < n_grp) ? hix2_h_bits2f(k_row[g * 32u + lane]) : 0.0f;
                k_val[g] = kv;
                dot = fmaf(q[g], kv, dot);
            }
            const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
            float p = 0.0f;
            if (score > high) {
                const float corr = rkv_exp_f32(high - score);
                denom *= corr;
                #pragma unroll
                for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) acc[g] *= corr;
                high = score;
                p = 1.0f;
            } else {
                p = rkv_exp_f32(score - high);
            }
            denom += p;
            #pragma unroll
            for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
                acc[g] = fmaf(p, k_val[g], acc[g]);
            }
        }
    }

    // Phase 2: Compressed HI2-KV rows in the rotated FWHT-32 basis (k_pe exact FP16).
    const uint32_t sel_lo = (k_start > swa_count) ? (k_start - swa_count) : 0u;
    const uint32_t sel_hi = (k_end > swa_count) ? (k_end - swa_count) : 0u;
    if (sel_lo < sel_hi && a.main_kv_va != 0ull && sel_ptr != nullptr) {
        // Single basis change into FWHT-32 domain for c_kv groups only; k_pe stays untouched.
        #pragma unroll
        for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
            if (g < c_grp) {
                q[g] = hix2_kir::rkv_fwht32_fwd(q[g], lane, g);
                acc[g] = hix2_kir::rkv_fwht32_fwd(acc[g], lane, g);
            }
        }

        G_CPTR(uint8_t) main_ptr = reinterpret_cast<G_CPTR(uint8_t)>(a.main_kv_va);
        G_CPTR(uint16_t) sink_kv_ptr = (a.sink_kv_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint16_t)>(a.sink_kv_va)
            : nullptr;

        for (uint32_t s_idx = sel_lo; s_idx < sel_hi; ++s_idx) {
            const int32_t crow = sel_ptr[s_idx];
            if (crow < 0) continue;
            const uint32_t urow = static_cast<uint32_t>(crow);

            float k_val[kRkvMaxGroups];
            float dot = 0.0f;
            if (sink_kv_ptr != nullptr && urow < a.sink_rows) {
                G_CPTR(uint16_t) srow = sink_kv_ptr + static_cast<uint64_t>(urow) * a.head_dim;
                #pragma unroll
                for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
                    float kv = (g < n_grp) ? hix2_h_bits2f(srow[g * 32u + lane]) : 0.0f;
                    if (g < c_grp) kv = hix2_kir::rkv_fwht32_fwd(kv, lane, g);
                    k_val[g] = kv;
                    dot = fmaf(q[g], kv, dot);
                }
            } else {
                G_CPTR(uint8_t) rec = main_ptr + static_cast<uint64_t>(urow) * row_bytes;
                G_CPTR(uint16_t) pe_ptr = reinterpret_cast<G_CPTR(uint16_t)>(rec + k_pe_off);
                #pragma unroll
                for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
                    float kv = 0.0f;
                    if (g < c_grp) {
                        kv = hix2_kir::rkv_decode_group32(lane, g, c_dim, a.kv_mode, rec);
                    } else if (g < n_grp) {
                        kv = hix2_h_bits2f(pe_ptr[(g - c_grp) * 32u + lane]);
                    }
                    k_val[g] = kv;
                    dot = fmaf(q[g], kv, dot);
                }
            }
            const float score = hix2_kir::rkv_wave_sum_asc_f32(dot) * a.scale;
            float p = 0.0f;
            if (score > high) {
                const float corr = rkv_exp_f32(high - score);
                denom *= corr;
                #pragma unroll
                for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) acc[g] *= corr;
                high = score;
                p = 1.0f;
            } else {
                p = rkv_exp_f32(score - high);
            }
            denom += p;
            #pragma unroll
            for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
                acc[g] = fmaf(p, k_val[g], acc[g]);
            }
        }

        // Single inverse basis change back to standard space for c_kv groups.
        #pragma unroll
        for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
            if (g < c_grp) {
                acc[g] = hix2_kir::rkv_fwht32_inv(acc[g], lane, g);
            }
        }
    }

    if (split_k > 1u) {
        const uint64_t lse_idx = (static_cast<uint64_t>(m) * split_k + sp) * a.n_heads + head;
        reinterpret_cast<G_PTR(float2)>(a.partial_lse_va)[lse_idx] = (denom > 0.0f)
            ? make_float2(high, denom)
            : make_float2(-1.0e30f, 0.0f);
        if (denom > 0.0f) {
            G_PTR(float) po_row = reinterpret_cast<G_PTR(float)>(a.partial_o_va) +
                lse_idx * static_cast<uint64_t>(a.head_dim);
            #pragma unroll
            for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
                if (g < n_grp) po_row[g * 32u + lane] = acc[g];
            }
        }
        return;
    }

    const float sink_val = reinterpret_cast<G_CPTR(float)>(a.sink_va)[head];
    const float max_high = fmaxf(high, sink_val);
    const float corr_w = (denom > 0.0f) ? rkv_exp_f32(high - max_high) : 0.0f;
    const float tot_denom = rkv_exp_f32(sink_val - max_high) + ((denom > 0.0f) ? (denom * corr_w) : 0.0f);
    const float scale_out = (tot_denom > 0.0f) ? (corr_w / tot_denom) : 0.0f;

    G_PTR(uint16_t) out_row = reinterpret_cast<G_PTR(uint16_t)>(a.out_va) +
        (static_cast<uint64_t>(m) * a.n_heads + head) * a.head_dim;
    #pragma unroll
    for (uint32_t g = 0u; g < kRkvMaxGroups; ++g) {
        if (g < n_grp) out_row[g * 32u + lane] = hix2_f2h_bits(acc[g] * scale_out);
    }
}
