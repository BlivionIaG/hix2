// HIX2-KIR: DeepSeek-V4.1 MLA-KVStream (B=1 compressed row = 1 KiB Wave32 burst).
// Reuses the shared deterministic 7-step CLOCK allocator in `hix2_kv_ring.h`.
#include "deepseek41/hix2_dsv41_kvstream_abi.h"
#include "hix2_common.h"
#include "hix2_kv_ring.h"

// Grid: (1, 1, 1), Block: (1024, 1, 1)
extern "C" __global__ __launch_bounds__(1024)
void hix2_ds41_mla_kv_resolve_meta(Hix2Ds41MlaKvResolveArgs args) {
    constexpr int kThreads = 1024;
    constexpr int kClaimCap = 4096;
    if (blockIdx.x != 0u) return;

    const int tid = static_cast<int>(threadIdx.x);
    if (args.ctl_va == 0ull) return;
    G_PTR(int32_t) ctl = reinterpret_cast<G_PTR(int32_t)>(args.ctl_va);

    const int rows = static_cast<int>(args.n_rows);
    const int slots = static_cast<int>(args.n_slots);
    if (rows <= 0 || slots <= 0 || args.n_items == 0u ||
        args.items_va == 0ull || args.res_va == 0ull || args.slot_block_va == 0ull ||
        args.slot_state_va == 0ull || args.miss_row_va == 0ull || args.miss_slot_va == 0ull) {
        if (tid == 0) ctl[2] = 0;
        return;
    }

    G_CPTR(Hix2Ds41MlaKvResolveItem) items =
        reinterpret_cast<G_CPTR(Hix2Ds41MlaKvResolveItem)>(args.items_va);
    G_PTR(int32_t) res = reinterpret_cast<G_PTR(int32_t)>(args.res_va);
    G_PTR(int32_t) slot_block = reinterpret_cast<G_PTR(int32_t)>(args.slot_block_va);
    G_PTR(int32_t) slot_state = reinterpret_cast<G_PTR(int32_t)>(args.slot_state_va);
    G_PTR(int32_t) miss_row = reinterpret_cast<G_PTR(int32_t)>(args.miss_row_va);
    G_PTR(int32_t) miss_slot = reinterpret_cast<G_PTR(int32_t)>(args.miss_slot_va);

    __shared__ Hix2KvResolveSmem<kThreads, kClaimCap> sm;
    if (tid == 0) {
        int ep = static_cast<int>(static_cast<uint32_t>(ctl[0]) + 1u);
        if (ep <= 0) ep = 1;
        const int h = ctl[1];
        sm.s_epoch = ep;
        sm.s_hand = (h >= 0 && h < slots) ? h : 0;
        sm.s_lookups = 0;
        sm.s_distinct = 0;
        sm.s_placed = 0;
        sm.s_overflow = 0;
        sm.s_claims = 0;
        sm.s_hits = 0;
        sm.s_free = 0;
        ctl[2] = 0;
    }
    __syncthreads();

    const int epoch = sm.s_epoch;
    int lookups = 0;
    int hits = 0;

    for (uint32_t bi = 0u; bi < args.n_items; ++bi) {
        const Hix2Ds41MlaKvResolveItem it = items[bi];
        if (it.m_tokens == 0u) continue;
        const uint32_t pos0 = (it.pos_ptr_va != 0ull)
            ? *reinterpret_cast<G_CPTR(uint32_t)>(it.pos_ptr_va)
            : it.pos_start;
        G_CPTR(uint32_t) row_map = (it.row_map_va != 0ull)
            ? reinterpret_cast<G_CPTR(uint32_t)>(it.row_map_va)
            : nullptr;

        if (it.use_sparse != 0u && it.selected_va != 0ull &&
            it.selected_k > 0u && it.selected_stride > 0u) {
            G_CPTR(int32_t) sel_base = reinterpret_cast<G_CPTR(int32_t)>(it.selected_va);
            for (uint32_t t = 0u; t < it.m_tokens; ++t) {
                const uint32_t cur_pos = pos0 + t;
                const uint32_t sel_avail = (it.ratio > 0u) ? ((cur_pos + 1u) / it.ratio) : args.n_rows;
                const uint32_t sel_count = (sel_avail < it.selected_k) ? sel_avail : it.selected_k;
                G_CPTR(int32_t) sel = sel_base + static_cast<uint64_t>(t) * it.selected_stride;
                for (uint32_t idx = static_cast<uint32_t>(tid); idx < sel_count; idx += static_cast<uint32_t>(kThreads)) {
                    const int32_t crow = sel[idx];
                    if (crow < 0 || static_cast<uint32_t>(crow) >= sel_avail) continue;
                    int32_t b;
                    if (row_map != nullptr) {
                        const uint32_t mapped = row_map[static_cast<uint32_t>(crow)];
                        if (mapped >= args.n_rows) continue;
                        b = static_cast<int32_t>(mapped);
                    } else {
                        const uint64_t rb = static_cast<uint64_t>(it.base_row) + static_cast<uint64_t>(static_cast<uint32_t>(crow));
                        if (rb >= static_cast<uint64_t>(args.n_rows)) continue;
                        b = static_cast<int32_t>(rb);
                    }
                    hix2_kv_probe_and_claim(
                        b, rows, slots, epoch, kClaimCap,
                        res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                }
            }
        } else {
            const uint32_t total_end = pos0 + it.m_tokens;
            const uint32_t n_logical = (it.ratio > 0u) ? (total_end / it.ratio) : total_end;
            for (uint32_t r = static_cast<uint32_t>(tid); r < n_logical; r += static_cast<uint32_t>(kThreads)) {
                int32_t b;
                if (row_map != nullptr) {
                    const uint32_t mapped = row_map[r];
                    if (mapped >= args.n_rows) continue;
                    b = static_cast<int32_t>(mapped);
                } else {
                    const uint64_t rb = static_cast<uint64_t>(it.base_row) + static_cast<uint64_t>(r);
                    if (rb >= static_cast<uint64_t>(args.n_rows)) continue;
                    b = static_cast<int32_t>(rb);
                }
                hix2_kv_probe_and_claim(
                    b, rows, slots, epoch, kClaimCap,
                    res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
            }
        }
    }
    __syncthreads();

    hix2_kv_clock_finish_claims<kThreads, kClaimCap, false>(
        res, slot_block, slot_state, ctl, miss_row, miss_slot,
        rows, slots, epoch, lookups, hits, sm);
}

// Grid: (min(n_slots, 64), 1, 1), Block: (256, 1, 1)
// Fast path (row_bytes == 1024): 1 Wave32 = 1 KiB coalesced uint4 row copy (8 rows/CTA).
extern "C" __global__ __launch_bounds__(256)
void hix2_ds41_mla_kv_copy_misses(Hix2Ds41MlaKvCopyMissesArgs args) {
    if (args.ctl_va == 0ull || args.miss_row_va == 0ull || args.miss_slot_va == 0ull ||
        args.host_mirror_va == 0ull || args.vram_ring_va == 0ull ||
        (args.row_bytes & 15u) != 0u || args.row_bytes == 0u) {
        return;
    }

    if (args.row_bytes == HIX2_DS41_MLA_KV_ROW_BYTES) {
        G_CPTR(int32_t) ctl = reinterpret_cast<G_CPTR(int32_t)>(args.ctl_va);
        const int placed = ctl[2];
        if (placed <= 0) return;

        G_CPTR(int32_t) miss_row = reinterpret_cast<G_CPTR(int32_t)>(args.miss_row_va);
        G_CPTR(int32_t) miss_slot = reinterpret_cast<G_CPTR(int32_t)>(args.miss_slot_va);
        G_CPTR(hix2_kv_v16) host16 = reinterpret_cast<G_CPTR(hix2_kv_v16)>(args.host_mirror_va);
        G_PTR(hix2_kv_v16) ring16 = reinterpret_cast<G_PTR(hix2_kv_v16)>(args.vram_ring_va);

        constexpr uint32_t kWavesPerCta = 8u;
        constexpr uint32_t kV16PerRow = HIX2_DS41_MLA_KV_ROW_BYTES >> 4; // 64 x uint4
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        const uint32_t wave = tid >> 5;
        const uint32_t lane = tid & 31u;
        const uint32_t wave_global = static_cast<uint32_t>(blockIdx.x) * kWavesPerCta + wave;
        const uint32_t wave_stride = static_cast<uint32_t>(gridDim.x) * kWavesPerCta;

        for (uint32_t k = wave_global; k < static_cast<uint32_t>(placed); k += wave_stride) {
            const int32_t src_r = miss_row[k];
            const int32_t dst_s = miss_slot[k];
            if (src_r < 0 || static_cast<uint32_t>(src_r) >= args.n_rows ||
                dst_s < 0 || static_cast<uint32_t>(dst_s) >= args.n_slots) {
                continue;
            }
            G_CPTR(hix2_kv_v16) src = host16 + static_cast<uint64_t>(static_cast<uint32_t>(src_r)) * kV16PerRow;
            G_PTR(hix2_kv_v16) dst = ring16 + static_cast<uint64_t>(static_cast<uint32_t>(dst_s)) * kV16PerRow;
            const hix2_kv_v16 a0 = src[lane];
            const hix2_kv_v16 a1 = src[lane + 32u];
            dst[lane] = a0;
            dst[lane + 32u] = a1;
        }
        return;
    }

    hix2_kv_copy_misses_grid<256, 2>(
        static_cast<uint32_t>(blockIdx.x),
        static_cast<uint32_t>(gridDim.x),
        static_cast<uint32_t>(threadIdx.x),
        args.ctl_va,
        args.miss_row_va,
        args.miss_slot_va,
        args.host_mirror_va,
        args.vram_ring_va,
        args.row_bytes,
        args.n_rows,
        args.n_slots);
}
