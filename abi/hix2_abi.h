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

#ifdef __cplusplus
}
#endif

#endif /* HIX2_ABI_H */
