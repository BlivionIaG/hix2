#include "hix2_rdna.h"

struct Hix2BlitCopyArgs {
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t nbytes;
};

extern "C" __global__ __launch_bounds__(256)
void hix2_blit_copy(Hix2BlitCopyArgs args) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
    const uint64_t n = args.nbytes;
    uint64_t pos = 0ull;
    if (((args.dst_va | args.src_va) & 15ull) == 0ull) {
        const uint64_t n16 = n >> 4;
        G_CPTR(uint4) s4 = reinterpret_cast<G_CPTR(uint4)>(args.src_va);
        G_PTR(uint4) d4 = reinterpret_cast<G_PTR(uint4)>(args.dst_va);
        for (uint64_t i = tid; i < n16; i += stride) d4[i] = s4[i];
        pos = n16 << 4;
    }
    G_CPTR(uint8_t) s1 = reinterpret_cast<G_CPTR(uint8_t)>(args.src_va);
    G_PTR(uint8_t) d1 = reinterpret_cast<G_PTR(uint8_t)>(args.dst_va);
    for (uint64_t i = pos + tid; i < n; i += stride) d1[i] = s1[i];
}
