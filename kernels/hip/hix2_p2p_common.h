#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

struct Hix2P2pValIdxPair {
    float v;
    uint32_t idx;
};

__device__ __forceinline__ uint64_t hix2_p2p_ms_code(
    uint32_t phase, uint32_t peer, uint32_t seq, uint64_t ms, uint32_t bits) {
    const uint64_t u = (ms / 16ull > 0xFFFFull) ? 0xFFFFull : (ms / 16ull);
    return (1ull | static_cast<uint64_t>(bits)) |
           (static_cast<uint64_t>(phase & 0xFu) << 8) |
           (static_cast<uint64_t>(peer & 0xFu) << 12) |
           (u << 16) |
           (static_cast<uint64_t>(seq) << 32);
}

__device__ __forceinline__ uint32_t hix2_g_atomic_load_sys_u32(G_CPTR(uint32_t) p) {
    return __hip_atomic_load(const_cast<G_PTR(uint32_t)>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hix2_g_atomic_store_sys_u32(G_PTR(uint32_t) p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hix2_g_atomic_store_sys_u64(G_PTR(uint64_t) p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void hix2_p2p_abort_ms(
    G_PTR(uint32_t) timeout_p,
    G_PTR(uint64_t) report_p,
    uint32_t phase,
    uint32_t peer,
    uint32_t seq,
    uint64_t ms,
    uint32_t bits) {
    uint32_t expected = 0u;
    if (__atomic_compare_exchange_n(timeout_p, &expected, 1u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        hix2_g_atomic_store_sys_u64(report_p, hix2_p2p_ms_code(phase, peer, seq, ms, bits));
    }
}

__device__ __forceinline__ bool hix2_p2p_before(uint32_t flag, uint32_t seq) {
    return static_cast<int32_t>(flag - seq) < 0;
}

__device__ __forceinline__ void hix2_p2p_announce(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq) {
    // Write to peers first, own slot LAST so peer probe checks accurately see all prior stores flushed.
    for (uint32_t k = 1u; k <= world; ++k) {
        const uint32_t j = (rank + k) % world;
        G_PTR(uint32_t) dst_flags = reinterpret_cast<G_PTR(uint32_t)>(ps->peer_flags_va[j]);
        hix2_g_atomic_store_sys_u32(&dst_flags[rank], seq);
    }
}

__device__ __forceinline__ bool hix2_p2p_peer_announced(
    G_CPTR(Hix2P2pState) ps,
    uint32_t j,
    uint32_t seq) {
    G_CPTR(uint32_t) pflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[j]);
    const uint32_t v = __hip_atomic_load(const_cast<G_PTR(uint32_t)>(&pflags[j]), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return !hix2_p2p_before(v, seq);
}

__device__ __forceinline__ bool hix2_p2p_wait_peers(
    G_CPTR(Hix2P2pState) ps,
    uint32_t rank,
    uint32_t world,
    uint32_t seq,
    bool track_live,
    G_PTR(uint32_t) timeout_p,
    G_PTR(uint64_t) report_p) {
    G_CPTR(uint32_t) myflags = reinterpret_cast<G_CPTR(uint32_t)>(ps->peer_flags_va[rank]);
    const uint64_t wait_ticks = ps->wait_ticks;
    const uint64_t ticks_per_ms = (ps->ticks_per_ms != 0ull) ? ps->ticks_per_ms : 100000ull;
    const uint64_t slow_ticks = HIX2_AR_SLOW_MS * ticks_per_ms;

    for (uint32_t j = 0u; j < world; ++j) {
        if (j == rank) continue;
        uint32_t poll_iter = 0u;
        uint64_t t0 = 0ull;
        uint64_t dt = 0ull;
        uint64_t next_probe = slow_ticks;
        int64_t seen_dt = -1;
        uint32_t bits = 0u;
        bool live = false;
        while (hix2_p2p_before(hix2_g_atomic_load_sys_u32(&myflags[j]), seq)) {
            __builtin_amdgcn_s_sleep(1);
            if ((++poll_iter & 255u) != 0u) continue;
            const uint64_t now = gpu_wall_clock64();
            if (t0 == 0ull) t0 = now;
            dt = now - t0;
            if (dt < next_probe && dt <= wait_ticks) continue;
            next_probe = dt + HIX2_AR_PROBE_MS * ticks_per_ms;
            if (seen_dt < 0 && hix2_p2p_peer_announced(ps, j, seq)) {
                seen_dt = static_cast<int64_t>(dt);
                bits = HIX2_AR_REC_SEEN;
            }
            const bool lost = (seen_dt >= 0) && ((dt - static_cast<uint64_t>(seen_dt)) > HIX2_AR_LOST_MS * ticks_per_ms);
            const bool aborted_elsewhere = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u);
            if (lost || dt > wait_ticks || aborted_elsewhere) {
                if (!hix2_p2p_before(hix2_g_atomic_load_sys_u32(&myflags[j]), seq)) {
                    break;
                }
                hix2_p2p_abort_ms(timeout_p, report_p, 2u, j, seq, dt / ticks_per_ms, bits);
                return true;
            }
            if (track_live) {
                hix2_g_atomic_store_sys_u64(&report_p[1], hix2_p2p_ms_code(2u, j, seq, dt / ticks_per_ms, HIX2_AR_REC_LIVE | bits));
                live = true;
            }
        }
        if (track_live && (live || dt > slow_ticks)) {
            hix2_g_atomic_store_sys_u64(&report_p[1], hix2_p2p_ms_code(2u, j, seq, dt / ticks_per_ms, bits));
        }
    }
    return false;
}

__device__ __forceinline__ float4 hix2_p2p_load_sum_f4(
    G_CPTR(Hix2P2pState) ps,
    uint32_t slot,
    uint32_t rank,
    uint32_t world,
    uint64_t max_elems4,
    float4 self_val,
    uint32_t idx4) {
    G_CPTR(float4) mine4 = reinterpret_cast<G_CPTR(float4)>(ps->peer_stage_va[rank]) +
                           (static_cast<uint64_t>(slot) * world) * max_elems4;
    if (world == 2u) {
        const float4 pv = mine4[static_cast<uint64_t>(1u - rank) * max_elems4 + idx4];
        const float4 v0 = (rank == 0u) ? self_val : pv;
        const float4 v1 = (rank == 0u) ? pv : self_val;
        return make_float4(v0.x + v1.x, v0.y + v1.y, v0.z + v1.z, v0.w + v1.w);
    }
    if (world == 4u) {
        const float4 v0 = (rank == 0u) ? self_val : static_cast<float4>(mine4[0ull * max_elems4 + idx4]);
        const float4 v1 = (rank == 1u) ? self_val : static_cast<float4>(mine4[1ull * max_elems4 + idx4]);
        const float4 v2 = (rank == 2u) ? self_val : static_cast<float4>(mine4[2ull * max_elems4 + idx4]);
        const float4 v3 = (rank == 3u) ? self_val : static_cast<float4>(mine4[3ull * max_elems4 + idx4]);
        return make_float4(
            ((v0.x + v1.x) + v2.x) + v3.x,
            ((v0.y + v1.y) + v2.y) + v3.y,
            ((v0.z + v1.z) + v2.z) + v3.z,
            ((v0.w + v1.w) + v2.w) + v3.w);
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t j = 0u; j < world; ++j) {
        const float4 v4 = (j == rank) ? self_val : static_cast<float4>(mine4[static_cast<uint64_t>(j) * max_elems4 + idx4]);
        s0 += v4.x;
        s1 += v4.y;
        s2 += v4.z;
        s3 += v4.w;
    }
    return make_float4(s0, s1, s2, s3);
}

__device__ __forceinline__ float hix2_p2p_load_sum_f1(
    G_CPTR(Hix2P2pState) ps,
    uint32_t slot,
    uint32_t rank,
    uint32_t world,
    uint64_t max_elems,
    float self_val,
    uint32_t idx) {
    G_CPTR(float) mine = reinterpret_cast<G_CPTR(float)>(ps->peer_stage_va[rank]) +
                         (static_cast<uint64_t>(slot) * world) * max_elems;
    if (world == 2u) {
        const float pv = mine[static_cast<uint64_t>(1u - rank) * max_elems + idx];
        const float v0 = (rank == 0u) ? self_val : pv;
        const float v1 = (rank == 0u) ? pv : self_val;
        return v0 + v1;
    }
    if (world == 4u) {
        const float v0 = (rank == 0u) ? self_val : mine[0ull * max_elems + idx];
        const float v1 = (rank == 1u) ? self_val : mine[1ull * max_elems + idx];
        const float v2 = (rank == 2u) ? self_val : mine[2ull * max_elems + idx];
        const float v3 = (rank == 3u) ? self_val : mine[3ull * max_elems + idx];
        return ((v0 + v1) + v2) + v3;
    }
    float s = 0.0f;
    for (uint32_t j = 0u; j < world; ++j) {
        s += (j == rank) ? self_val : mine[static_cast<uint64_t>(j) * max_elems + idx];
    }
    return s;
}
