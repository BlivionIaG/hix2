#ifndef HIX2_LFM3_ABI_H
#define HIX2_LFM3_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LFM block primitives (kernels/hip/lfm3_block.hip), shared by every LFM3-Omni stack. */

struct Hix2Lfm3RmsNormArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t resid_va; /* 0 = none; may alias out_va */
    uint64_t out_va;
    uint32_t hidden;
    float eps;
};

struct Hix2Lfm3SwigluArgs {
    uint64_t a_va;
    uint64_t b_va;
    uint64_t out_va;
    uint64_t n;
};

struct Hix2Lfm3ShortConvArgs {
    uint64_t bcx_va;
    uint64_t w_va;
    uint64_t state_va; /* [hidden][ksize-1] f16 ring */
    uint64_t out_va;
    uint32_t hidden;
    uint32_t m_tokens;
    uint32_t ksize;
    uint32_t update_state;
};

struct Hix2Lfm3QkPrepArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t block_table_va;
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t rope_angles;
    float rope_theta;
    float eps;
};

struct Hix2Lfm3AttnArgs {
    uint64_t q_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint64_t block_table_va;
    uint64_t partial_va; /* split-K scratch: [m][n_q][n_splits][head_dim + 2] f32 = {max, sum, acc[hd]} (decode path only) */
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t window; /* 0 = full causal */
    uint32_t m_tokens;
    uint32_t n_splits; /* split-K chunks per (token, head); set by the launcher */
};

struct Hix2Lfm3EmbedArgs {
    uint64_t embed_va; /* [vocab, hidden] f16 */
    uint64_t ids_va;   /* [m] u32 */
    uint64_t out_va;   /* [m, hidden] f16 */
    uint32_t hidden;
    uint32_t m_tokens;
};

#ifdef __cplusplus
}
#endif

#endif /* HIX2_LFM3_ABI_H */
