#ifndef HIX2_DSV41_SPOTLIGHT_MLA_ABI_H
#define HIX2_DSV41_SPOTLIGHT_MLA_ABI_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Compressed main KV quantization modes matching DeepSeek-V4.1 runtime. */
#define HIX2_DS41_SPOTLIGHT_MLA_KV_FP16     0u
#define HIX2_DS41_SPOTLIGHT_MLA_KV_INT8_G32 1u

/* Wave32 DeepSeek-V4.1 MLA Spotlight arguments (160 bytes, 8-byte aligned).
 *
 * Used by:
 *   - hix2_ds41_spotlight_mla_lse_f16:   grid=(q_m, n_heads, 1), block=(32, 1, 1)
 *   - hix2_ds41_spotlight_mla_accum_f16: grid=(ctx_len, head_weights_va != 0 ? 1 : n_heads, 1), block=(32, 1, 1)
 *
 * Computes exact Sparse MLA attention probability mass:
 *   score(q, k) = (q_nope . c_kv + q_pe . k_pe) * attn_scale * inv_temp
 * over BOTH:
 *   1. Sliding window keys in [max(0, q_pos + 1 - window_cap), q_pos]
 *      (reading recent_kv_va for kpos >= recent_pos_start, else window_va[kpos % window_cap])
 *   2. DSA sparse selected compressed rows in selected_va[qi, 0..min(selected_k, (q_pos + 1) / ratio))
 *      (reading main_kv_va directly, or via res_va[crow] when res_va != 0 for VRAM CLOCK ring mode),
 *      supporting both FP16 (head_dim * 2 B/row) and INT8 per-32 (head_dim + 4*(head_dim/32) B/row).
 *
 * Optional per-head sink logits (sink_va, float[n_heads], natural-log base e) are folded into
 * the base-2 softmax LSE denominator identically to dsv41_sparse_mla.hip.
 *
 * Probability mass from each selected compressed row `crow` (summarizing tokens
 * [crow * ratio, (crow + 1) * ratio)) is distributed uniformly as `p / ratio` across
 * constituent context tokens inside [ctx_start, ctx_start + ctx_len).
 */
struct Hix2Ds41SpotlightMlaArgs {
    uint64_t q_va;              /* [q_m, n_heads, head_dim] FP16 (contiguous [q_nope | q_pe]) */
    uint64_t window_va;         /* [window_cap, head_dim] FP16 ring buffer */
    uint64_t recent_kv_va;      /* optional [chunk_m, head_dim] FP16 for kpos >= recent_pos_start (0 = none) */
    uint64_t main_kv_va;        /* compressed main KV (FP16 or INT8 g32) or VRAM ring base (0 = SWA only) */
    uint64_t selected_va;       /* optional [q_m, selected_stride] int32_t DSA sparse row ids (0 = SWA only) */
    uint64_t res_va;            /* optional [n_rows] int32_t ring residency table (0 = direct) */
    uint64_t sink_va;           /* optional [n_heads] float attention sink logits (0 = none) */
    uint64_t lse_l2_va;         /* [q_m, n_heads] FP32 base-2 log-sum-exp */
    uint64_t head_weights_va;   /* optional [n_heads] FP32 (0 = per-head output) */
    uint64_t head_inv_temps_va; /* optional [n_heads] FP32 inv softmax temps (0 = 1.0) */
    uint64_t out_scores_va;     /* [ctx_len] if weighted else [n_heads, ctx_len] FP32 (+=) */
    uint32_t n_heads;           /* local heads on this rank (> 0) */
    uint32_t head_dim;          /* nope_dim + rope_dim (<= 512, multiple of 4; multiple of 32 for INT8) */
    uint32_t rope_dim;          /* tail RoPE dim (<= head_dim; q_pe/k_pe at [head_dim - rope_dim, head_dim)) */
    uint32_t window_cap;        /* sliding window size (> 0 for SWA, 0 = disabled) */
    uint32_t ratio;             /* compression ratio (> 0 for compressed main KV, 0 = SWA only) */
    uint32_t selected_k;        /* max sparse rows per query */
    uint32_t selected_stride;   /* int32_t stride per query row in selected_va */
    uint32_t n_rows;            /* logical host rows when res_va != 0 (0 = unchecked) */
    uint32_t n_slots;           /* VRAM ring slots when res_va != 0 (0 = unchecked) */
    uint32_t kv_mode;           /* HIX2_DS41_SPOTLIGHT_MLA_KV_* */
    uint32_t q_m;               /* number of query tokens in this launch */
    uint32_t q_pos_start;       /* sequence position of query token 0 */
    uint32_t recent_pos_start;  /* sequence position of recent_kv_va row 0 */
    uint32_t ctx_start;         /* first context token position to score */
    uint32_t ctx_len;           /* number of context tokens to score */
    float    attn_scale;        /* 0.0f => 1.0f / sqrtf((float)head_dim) */
    float    inv_q_total;       /* 1.0f / total_probe_tokens */
    uint32_t pad0;              /* 8-byte tail padding */
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2Ds41SpotlightMlaArgs) == 160, "Hix2Ds41SpotlightMlaArgs size mismatch");
#endif

#endif /* HIX2_DSV41_SPOTLIGHT_MLA_ABI_H */
