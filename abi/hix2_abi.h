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

#ifdef __cplusplus
}
#endif

#endif /* HIX2_ABI_H */
