#ifndef HIX2_QUANT_ABI_H
#define HIX2_QUANT_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SEED_COL 0x12345678u
#define HIX2_SEED_ROW 0x9E3779B9u
#define HIX2_HASH_MUL 2654435761u
#define HIX2_TILE     128u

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

struct Hix2Hi2ExpertDesc {
    uint64_t w_i3_va;
    uint64_t w_i4_va;
    uint64_t w_i2_va;
    uint64_t row_scale_va;
    uint64_t row_id_va;
    uint64_t inv_col_scale_va;
    uint64_t cb2_va;
    uint64_t cb4_va;
    uint64_t w_i3_i8_va;
    uint64_t w_i4_i8_va;
    uint64_t w_i2_i8_va;
    uint64_t row_scale_i8_va;
    uint32_t cb3_pack[4];
    uint32_t cb2_i8;
    uint32_t cb3_i8[2];
    uint32_t cb4_i8[4];
    uint32_t r_total;
    uint32_t c3;
    uint32_t c4;
    uint32_t c2;
    uint32_t k_pad;
};

struct Hix2MoeCtaInfo {
    int32_t eid;
    int32_t start;
    int32_t count;
    int32_t pad;
};

struct Hix2MoeSortTilesArgs {
    uint64_t router_ids_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t tile_bm;
};

struct Hix2MoeFwhtI8Args {
    uint64_t x_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t use_swiglu;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t act_off;
};

struct Hix2MoePrefillA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t experts_desc_va;
    uint64_t out_f16_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
};

struct Hix2BatchedMoeGroupArgs {
    uint64_t router_ids_va;
    uint64_t active_experts_va;
    uint64_t expert_offsets_va;
    uint64_t expert_pairs_va;
    uint64_t num_active_va;
    uint32_t m_batch;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t pad;
};

struct Hix2BatchedMoeFwhtArgs {
    uint64_t x_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t y_rot_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t use_swiglu;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t act_off;
};

struct Hix2BatchedHi2MoeArgs {
    uint64_t x_rot_va;
    uint64_t experts_desc_va;
    uint64_t active_experts_va;
    uint64_t expert_offsets_va;
    uint64_t expert_pairs_va;
    uint64_t num_active_va;
    uint64_t out_f16_va;
    uint32_t out_stride;
    uint32_t max_row_tiles;
    uint32_t pad0;
    uint32_t pad1;
};

/* -------------------------------------------------------------------------
 * HI2 v5.0 (hi2v5) ABI (R_GROUP=64 uniform blocks, byte-lane 2/3/4 + plain8)
 * ------------------------------------------------------------------------- */
#define HIX2_HI2V5_R_GROUP          64u
#define HIX2_HI2V5_FLAG_PLAIN8_ONLY (1u << 0)
#define HIX2_HI2V5_FLAG_UNIFORM_NB  (1u << 1)

#define HIX2_ACT_SWIGLU_NONE        0u
#define HIX2_ACT_SWIGLU_SOFTCAPPED  1u
#define HIX2_ACT_SWIGLU_PLAIN       2u /* standard silu(gate) * up (Qwen4) */

#define HIX2_V5_CB2_I8_DEFAULT      0x7F30D081u
#define HIX2_V5_CB3_I8_POS_DEFAULT  0x7F4F2E0Fu
#define HIX2_V5_CB3_I8_NEG_DEFAULT  0x81B1D2F1u

struct Hix2Hi2V5Desc {
    uint64_t codes_va;         /* K-first block-transposed words: block g at block_off[g], layout [wr, 64] */
    uint64_t block_off_va;     /* uint32_t[G_R + 1] word offsets into codes_va (each block padded to 64 rows) */
    uint64_t block_nbits_va;   /* uint8_t[G_R] bit-width in {2, 3, 4, 8} per 64-row block */
    uint64_t row_scale_va;     /* float[r_total] pre-folded scale */
    uint64_t inv_col_scale_va; /* optional uint16_t[k_cols] fp16 (0 if absent; mandatory 0 on MoE w13) */
    uint32_t cb2_i8;           /* 4x int8 LE: default 0x7F30D081 */
    uint32_t cb3_i8_pos;       /* 4x int8 [cb3[4], cb3[5], cb3[6], cb3[7]]: default 0x7F4F2E0F */
    uint32_t cb3_i8_neg;       /* 4x int8 [cb3[3], cb3[2], cb3[1], cb3[0]]: default 0x81B1D2F1 */
    uint32_t cb4_i8[4];        /* 16x int8 LE: ascending levels */
    uint32_t r_total;          /* logical output rows R */
    uint32_t k_cols;           /* logical input cols K (multiple of rot_in) */
    uint16_t rot_in;           /* 128, 256, or 512 */
    uint16_t rot_out;          /* 1 or 128 */
    uint32_t flags;            /* HIX2_HI2V5_FLAG_* | (uniform_nbits << 8) */
    uint32_t col_off;          /* global K shard offset for SEED_COL */
    uint32_t row_off;          /* global R shard offset for SEED_ROW */
    uint32_t pad;
};

struct Hix2FwhtQuantI8Args {
    uint64_t x_va;
    uint64_t inv_col_scale_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t n_rows;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_cols;
    uint32_t rot_in;
    uint32_t swiglu_mode;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t seed;
};

struct Hix2UnrotOut128Args {
    uint64_t in_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};

struct Hix2V5GemvA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t use_slc;
};

struct Hix2V5GemmA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t descs_va;
    uint64_t out_va;        /* out_f16/out_f32 (normal) or int32_t partial[split_k, pairs, out_stride] (split_k) */
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t out_f32;
    uint32_t split_k;       /* 0 or 1 = normal, >1 = K slices for hix2_v5_gemm_a8_splitk */
};

struct Hix2V5SplitKReduceArgs {
    uint64_t partial_va;    /* int32_t[split_k, m_tokens, r_total] */
    uint64_t row_scale_va;  /* float[r_total] */
    uint64_t x_sc_va;       /* float[m_tokens] */
    uint64_t out_va;        /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t out_stride;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t pad;
};

struct Hix2V5GemvA8ConvSiluArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t out_va;
    uint64_t conv_w_va;
    uint64_t conv_state_vas[4];
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t kernel_size;
    uint32_t update_state;
    uint32_t use_slc;
    uint32_t batched_slots;
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2V5GemvA8ConvSiluArgs) == 96, "Hix2V5GemvA8ConvSiluArgs size");
#endif

#endif /* HIX2_QUANT_ABI_H */
