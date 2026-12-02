#ifndef HIX2_ABI_H
#define HIX2_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SEED_COL 0x12345678u
#define HIX2_HASH_MUL 2654435761u
#define HIX2_TILE     128u
#define HIX2_WAVE     32u

struct Hix2PingArgs {
    uint64_t out_va;
    uint64_t val;
};

struct Hix2Fwht128Args {
    uint64_t x_va;
    uint64_t y_va;
    uint32_t num_tiles;
    uint32_t col_off;
    uint32_t seed;
    uint32_t pad;
};

struct Hix2FwhtScaleArgs {
    uint64_t x_va;
    uint64_t inv_col_scale_va;
    uint64_t y_va;
    uint32_t m_tokens;
    uint32_t k_local;
    uint32_t k_pad;
    uint32_t act_offset;
    uint32_t col_off;
    uint32_t seed;
};

struct Hix2GemvArgs {
    uint64_t x_rot_va;
    uint64_t w_i3_va;
    uint64_t w_i4_va;
    uint64_t w_i2_va;
    uint64_t row_scale_va;
    uint64_t row_id_va;
    uint64_t cb2_va;
    uint64_t cb4_va;
    uint64_t out_va;
    uint32_t cb3_pack[4];
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t c3;
    uint32_t c4;
    uint32_t c2;
    uint32_t k_pad;
};

struct Hix2RmsNormArgs {
    uint64_t x0_va;
    uint64_t x1_va;
    uint64_t weight_va;
    uint64_t out_f16_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2AttnResArgs {
    uint64_t block_states_va;
    uint64_t partial_va;
    uint64_t query_va;
    uint64_t norm_w_va;
    uint64_t out_f32_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t n_blocks;
    uint32_t num_queries;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2MsgGateDownArgs {
    uint64_t hidden_va;
    uint64_t msg_va;
    uint64_t w_down_va;
    uint64_t g_low_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    float eps;
};

struct Hix2MsgGateMixArgs {
    uint64_t hidden_va;
    uint64_t msg_va;
    uint64_t g_low_va;
    uint64_t w_forget_va;
    uint64_t w_msg_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    uint32_t pad;
};

struct Hix2SconvArgs {
    uint64_t x_va;
    uint64_t state_va;
    uint64_t weight_va;
    uint64_t dyn_w_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t num_heads;
    uint32_t is_dynamic;
    uint32_t x_is_f16;
    uint32_t seq_pos;
};

struct Hix2DenseGemvArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_f16_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t use_slc;
};

struct Hix2KvPrepArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_cache_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t seq_pos;
    float qk_clip;
    float rms_eps;
    uint32_t pad;
};

struct Hix2RelAttnArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_cache_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t seq_pos;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2RouterTopK8Args {
    uint64_t x_va;
    uint64_t w_router_va;
    uint64_t bias_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    float route_scale;
    uint32_t pad;
};

struct Hix2SwiGluArgs {
    uint64_t gate_up_va;
    uint64_t out_va;
    uint32_t n_rows;
    uint32_t inter_size;
    float gate_cap;
    float up_cap;
};

struct Hix2MoeAccumArgs {
    uint64_t expert_outs_va;
    uint64_t topk_weights_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

#ifdef __cplusplus
}
#endif

#endif /* HIX2_ABI_H */
