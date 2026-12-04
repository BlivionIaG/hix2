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

#ifdef __cplusplus
}
#endif

#endif /* HIX2_QUANT_ABI_H */
