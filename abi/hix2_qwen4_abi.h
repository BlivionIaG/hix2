#ifndef HIX2_QWEN4_ABI_H
#define HIX2_QWEN4_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_QWEN4_HC_COUNT          4u
#define HIX2_QWEN4_OUTPUT_GATE_SIG   0u
#define HIX2_QWEN4_OUTPUT_GATE_SILU  1u

struct Hix2Qwen4HcExpandArgs {
    uint64_t x_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t pad;
};

struct Hix2Qwen4HcNormArgs {
    uint64_t x_va;
    uint64_t weight_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float eps;
};

struct Hix2Qwen4HcSiluDivArgs {
    uint64_t x_io_va;
    uint32_t m_tokens;
    uint32_t dim;
    float inv_scale;
    uint32_t pad;
};

struct Hix2Qwen4HcGateMixArgs {
    uint64_t s_hat_va;
    uint64_t g_logits_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

struct Hix2Qwen4HcCombineArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

struct Hix2Qwen4PleGateArgs {
    uint64_t h_in_va;
    uint64_t key_va;
    uint64_t value_va;
    uint64_t norm_key_w_va;
    uint64_t norm_query_w_va;
    uint64_t norm_conv_w_va;
    uint64_t gated_out_va;
    uint64_t conv_in_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float eps;
};

struct Hix2Qwen4PleConvAddArgs {
    uint64_t h_io_va;
    uint64_t gated_va;
    uint64_t conv_in_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t total_dim;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t update_state;
    uint32_t pad;
};

struct Hix2Qwen4GdnConvSiluArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t update_state;
};

struct Hix2Qwen4GdnStepArgs {
    uint64_t qkv_va;
    uint64_t z_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t norm_w_va;
    uint64_t state_io_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    uint32_t output_gate_type;
    float eps;
    float q_scale;
};

struct Hix2Qwen4QsaPrepArgs {
    uint64_t q_gate_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t gate_out_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t block_size;
    float rope_theta;
    float eps;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
};

struct Hix2Qwen4QsaIdxPrepArgs {
    uint64_t qk_idx_va;
    uint64_t q_ln_w_va;
    uint64_t k_ln_w_va;
    uint64_t q_out_va;
    uint64_t k_raw_ring_va;
    uint64_t k_comp_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t compress_ratio;
    uint32_t rotary_dim;
    float rope_theta;
    float eps;
};

struct Hix2Qwen4QsaIdxTopkArgs {
    uint64_t q_idx_va;
    uint64_t k_comp_va;
    uint64_t scores_scratch_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    float idx_scale;
};

struct Hix2Qwen4QsaAttnArgs {
    uint64_t q_va;
    uint64_t gate_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    float attn_scale;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
};

struct Hix2Qwen4RouterTopk8Args {
    uint64_t x_va;
    uint64_t gate_w_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    uint32_t pad;
};

struct Hix2Qwen4MoeCombineArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

struct Hix2Qwen4EmbedInt8Args {
    uint64_t tok_ids_va;
    uint64_t row_i8_va;
    uint64_t row_scale_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t pad;
};

struct Hix2Qwen4HcDownSiluInjArgs {
    uint64_t s_hat_va;
    uint64_t down_w_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t r_hc;
    uint32_t hc_count;
    uint32_t hch_cols;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4HcUpGateMixArgs {
    uint64_t s_hat_va;
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4MoeHcCombineArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t inj_logits_va;
    uint64_t s_io_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t hc_count;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4GdnRecurrenceArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t state_io_va;
    uint64_t y_raw_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    float eps;
    float q_scale;
    uint32_t pad;
};

struct Hix2Qwen4GdnNormGateArgs {
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t output_gate_type;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4QsaAttnSplitArgs {
    uint64_t q_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    uint32_t num_splits;
    float attn_scale;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
    uint32_t pad;
};

struct Hix2Qwen4QsaAttnReduceArgs {
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_q_heads;
    uint32_t head_dim;
    uint32_t num_splits;
};

struct Hix2Qwen4QsaTailWarmupArgs {
    uint64_t scores_va;
    uint64_t max_scores_scratch_va;
    uint64_t out_warm_blocks_va;
    uint64_t out_warm_count_va;
    uint32_t num_tail_tokens;
    uint32_t num_comp_blocks;
    uint32_t score_stride;
    uint32_t comp_per_logical;
    uint32_t budget_blocks;
    uint32_t pad;
};

struct Hix2Qwen4QsaMissPlanArgs {
    uint64_t sel_blocks_va;
    uint64_t sel_count_va;
    uint64_t ram_to_vram_slot_va;
    uint64_t free_vram_slots_va;
    uint64_t out_planned_vram_slots_va;
    uint64_t out_blit_descs_va;
    uint64_t miss_count_va;
    uint64_t ram_pool_va;
    uint64_t vram_pool_va;
    uint64_t block_bytes;
    uint32_t ram_base_slot;
    uint32_t max_blocks_per_seq;
    uint32_t max_sel_blocks;
    uint32_t max_free_slots;
    uint32_t comp_per_logical;
    uint32_t reset_miss_count;
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2Qwen4HcExpandArgs) == 32, "Hix2Qwen4HcExpandArgs size");
static_assert(sizeof(struct Hix2Qwen4HcNormArgs) == 40, "Hix2Qwen4HcNormArgs size");
static_assert(sizeof(struct Hix2Qwen4HcSiluDivArgs) == 24, "Hix2Qwen4HcSiluDivArgs size");
static_assert(sizeof(struct Hix2Qwen4HcGateMixArgs) == 40, "Hix2Qwen4HcGateMixArgs size");
static_assert(sizeof(struct Hix2Qwen4HcCombineArgs) == 40, "Hix2Qwen4HcCombineArgs size");
static_assert(sizeof(struct Hix2Qwen4PleGateArgs) == 80, "Hix2Qwen4PleGateArgs size");
static_assert(sizeof(struct Hix2Qwen4PleConvAddArgs) == 64, "Hix2Qwen4PleConvAddArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnConvSiluArgs) == 40, "Hix2Qwen4GdnConvSiluArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnStepArgs) == 104, "Hix2Qwen4GdnStepArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaPrepArgs) == 112, "Hix2Qwen4QsaPrepArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaIdxPrepArgs) == 80, "Hix2Qwen4QsaIdxPrepArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaIdxTopkArgs) == 72, "Hix2Qwen4QsaIdxTopkArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaAttnArgs) == 104, "Hix2Qwen4QsaAttnArgs size");
static_assert(sizeof(struct Hix2Qwen4RouterTopk8Args) == 56, "Hix2Qwen4RouterTopk8Args size");
static_assert(sizeof(struct Hix2Qwen4MoeCombineArgs) == 64, "Hix2Qwen4MoeCombineArgs size");
static_assert(sizeof(struct Hix2Qwen4EmbedInt8Args) == 48, "Hix2Qwen4EmbedInt8Args size");
static_assert(sizeof(struct Hix2Qwen4HcDownSiluInjArgs) == 64, "Hix2Qwen4HcDownSiluInjArgs size");
static_assert(sizeof(struct Hix2Qwen4HcUpGateMixArgs) == 56, "Hix2Qwen4HcUpGateMixArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeHcCombineArgs) == 80, "Hix2Qwen4MoeHcCombineArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnRecurrenceArgs) == 88, "Hix2Qwen4GdnRecurrenceArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnNormGateArgs) == 56, "Hix2Qwen4GdnNormGateArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaAttnSplitArgs) == 112, "Hix2Qwen4QsaAttnSplitArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaAttnReduceArgs) == 48, "Hix2Qwen4QsaAttnReduceArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaTailWarmupArgs) == 56, "Hix2Qwen4QsaTailWarmupArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaMissPlanArgs) == 104, "Hix2Qwen4QsaMissPlanArgs size");
#endif

#endif /* HIX2_QWEN4_ABI_H */
