#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

__device__ __forceinline__ uint32_t hix2_phase_u32(uint32_t x) {
    asm volatile("" : "+v"(x));
    return x;
}

template <bool PinSgpr = true>
__device__ __forceinline__ uint32_t hix2_uniform_u32(uint32_t v) {
    uint32_t u = __builtin_amdgcn_readfirstlane(v);
    if constexpr (PinSgpr) {
        asm volatile("" : "+s"(u));
    }
    return u;
}

template <bool PinSgpr = true>
__device__ __forceinline__ uint64_t hix2_uniform_u64(uint64_t v) {
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    if constexpr (PinSgpr) {
        asm volatile("" : "+s"(lo), "+s"(hi));
    }
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ void hix2_partition_ctas(
    uint32_t cta,
    uint32_t mega_ctas,
    uint32_t n_groups,
    uint32_t& grp,
    uint32_t& local_cta,
    uint32_t& grp_ctas) {
    const uint32_t base = hix2_uniform_u32(mega_ctas / n_groups);
    const uint32_t rem = hix2_uniform_u32(mega_ctas - base * n_groups);
    const uint32_t big_total = hix2_uniform_u32(rem * (base + 1u));
    if (cta < big_total) {
        grp = hix2_uniform_u32(cta / (base + 1u));
        local_cta = hix2_uniform_u32(cta - grp * (base + 1u));
        grp_ctas = hix2_uniform_u32(base + 1u);
    } else {
        const uint32_t off = hix2_uniform_u32(cta - big_total);
        grp = hix2_uniform_u32(rem + off / base);
        local_cta = hix2_uniform_u32(off - (grp - rem) * base);
        grp_ctas = base;
    }
}

__device__ __forceinline__ uint32_t hix2_load_u32_glc(G_CPTR(uint32_t) p) {
    uint32_t v;
#if defined(HIX2_RDNA2)
    asm volatile(
        "global_load_dword %0, %1, off glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(p) : "memory");
#elif defined(HIX2_RDNA3)
    asm volatile(
        "global_load_b32 %0, %1, off glc dlc\n\t"
        "s_waitcnt vmcnt(0)"
        : "=v"(v) : "v"(p) : "memory");
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ float hix2_load_f32_glc(G_CPTR(float) p) {
    return __builtin_bit_cast(float, hix2_load_u32_glc(reinterpret_cast<G_CPTR(uint32_t)>(p)));
}

template <bool InvVec = true, bool InvSmem = true>
__device__ __forceinline__ void hix2_mega_barrier_sync(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t n_ctas,
    uint32_t* lds_gen) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t next_gen = (*lds_gen) + 1u;

    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (tid == 0u) {
        const uint32_t ticket = __atomic_fetch_add(ctr, 1u, __ATOMIC_RELAXED);
        if (ticket + 1u == next_gen * n_ctas) {
#if defined(HIX2_RDNA2)
            asm volatile(
                "global_store_dword %0, %1, off glc\n\t"
                "s_waitcnt_vscnt null, 0"
                :: "v"(gen), "v"(next_gen) : "memory");
#elif defined(HIX2_RDNA3)
            asm volatile(
                "global_store_b32 %0, %1, off glc\n\t"
                "s_waitcnt_vscnt null, 0"
                :: "v"(gen), "v"(next_gen) : "memory");
#endif
        } else {
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(gen);
                if (static_cast<int32_t>(cur_g - next_gen) >= 0) break;
                __builtin_amdgcn_s_sleep(0);
            }
        }
        *lds_gen = next_gen;
        if constexpr (InvVec) {
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();
    if constexpr (InvVec && InvSmem) {
        asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    } else if constexpr (InvVec) {
        asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    } else if constexpr (InvSmem) {
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
    }
}

template <
    typename StateT,
    bool InvVec = true,
    bool InvSmem = true,
    uint32_t FallbackCtas = 0u,
    bool PinSgpr = true>
__device__ __forceinline__ void hix2_mega_grid_sync(
    uint64_t state_va,
    uint32_t* lds_step_gen) {
    G_CPTR(StateT) st = reinterpret_cast<G_CPTR(StateT)>(hix2_uniform_u64<PinSgpr>(state_va));
    const uint32_t raw_mc = st->mega_ctas;
    const uint32_t mega_ctas = (FallbackCtas != 0u)
        ? hix2_uniform_u32<PinSgpr>((raw_mc != 0u) ? raw_mc : FallbackCtas)
        : hix2_uniform_u32<PinSgpr>(raw_mc);
    hix2_mega_barrier_sync<InvVec, InvSmem>(
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va),
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va),
        mega_ctas,
        lds_step_gen);
}

template <bool InvVec = true, bool InvSmem = true>
__device__ __forceinline__ void hix2_mega_group_sync(
    uint64_t ctr_va,
    uint64_t gen_va,
    uint32_t group_ctas,
    uint32_t* lds_group_gen) {
    hix2_mega_barrier_sync<InvVec, InvSmem>(
        reinterpret_cast<G_PTR(uint32_t)>(ctr_va),
        reinterpret_cast<G_PTR(uint32_t)>(gen_va),
        group_ctas,
        lds_group_gen);
}

static __device__ __attribute__((noinline)) void hix2_mega_barrier_sync_striped_slow(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t cta,
    uint32_t n_ctas,
    uint32_t next_gen,
    bool inv_vec,
    bool inv_smem) {
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    if (tid == 0u) {
        const uint32_t g = cta & 7u;
        const uint32_t grp_sz = (n_ctas + 7u - g) >> 3;
        G_PTR(uint32_t) g_ctr = ctr + g * 16u;
        G_PTR(uint32_t) m_ctr = ctr + 128u;
        G_PTR(uint32_t) g_gen = gen + g * 16u;
        const uint32_t ticket = __atomic_fetch_add(g_ctr, 1u, __ATOMIC_RELAXED);
        bool is_last = false;
        if (ticket + 1u == next_gen * grp_sz) {
            const uint32_t mt = __atomic_fetch_add(m_ctr, 1u, __ATOMIC_RELAXED);
            if (mt + 1u == next_gen * 8u) {
                is_last = true;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    G_PTR(uint32_t) gk = gen + k * 16u;
#if defined(HIX2_RDNA2)
                    asm volatile(
                        "global_store_dword %0, %1, off glc"
                        :: "v"(gk), "v"(next_gen) : "memory");
#elif defined(HIX2_RDNA3)
                    asm volatile(
                        "global_store_b32 %0, %1, off glc"
                        :: "v"(gk), "v"(next_gen) : "memory");
#else
                    *gk = next_gen;
#endif
                }
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            }
        }
        if (!is_last) {
            while (true) {
                const uint32_t cur_g = hix2_load_u32_glc(g_gen);
                if (static_cast<int32_t>(cur_g - next_gen) >= 0) break;
                __builtin_amdgcn_s_sleep(0);
            }
        }
        if (inv_vec) {
            asm volatile("buffer_gl1_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
        }
    }
    __syncthreads();
    if (inv_vec && inv_smem) {
        asm volatile("buffer_gl0_inv\n\ts_dcache_inv\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    } else if (inv_vec) {
        asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    } else if (inv_smem) {
        asm volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
    }
}

template <bool InvVec = true, bool InvSmem = true>
__device__ __forceinline__ void hix2_mega_barrier_sync_striped(
    G_PTR(uint32_t) ctr,
    G_PTR(uint32_t) gen,
    uint32_t cta,
    uint32_t n_ctas,
    uint32_t* lds_gen) {
    if (__builtin_expect(n_ctas <= 96u, 1)) {
        hix2_mega_barrier_sync<InvVec, InvSmem>(ctr, gen, n_ctas, lds_gen);
        return;
    }
    const uint32_t next_gen = (*lds_gen) + 1u;
    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    __syncthreads();
    if (static_cast<uint32_t>(threadIdx.x) == 0u) *lds_gen = next_gen;
    hix2_mega_barrier_sync_striped_slow(ctr, gen, cta, n_ctas, next_gen, InvVec, InvSmem);
}

template <
    typename StateT,
    bool InvVec = true,
    bool InvSmem = true,
    uint32_t FallbackCtas = 0u,
    bool PinSgpr = true>
__device__ __forceinline__ void hix2_mega_grid_sync_striped(
    uint64_t state_va,
    uint32_t* lds_step_gen) {
    G_CPTR(StateT) st = reinterpret_cast<G_CPTR(StateT)>(hix2_uniform_u64<PinSgpr>(state_va));
    const uint32_t raw_mc = st->mega_ctas;
    const uint32_t mega_ctas = (FallbackCtas != 0u)
        ? hix2_uniform_u32<PinSgpr>((raw_mc != 0u) ? raw_mc : FallbackCtas)
        : hix2_uniform_u32<PinSgpr>(raw_mc);
    const uint32_t cta = hix2_uniform_u32<PinSgpr>(static_cast<uint32_t>(blockIdx.x));
    hix2_mega_barrier_sync_striped<InvVec, InvSmem>(
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_ctr_va),
        reinterpret_cast<G_PTR(uint32_t)>(st->barrier_gen_va),
        cta,
        mega_ctas,
        lds_step_gen);
}
