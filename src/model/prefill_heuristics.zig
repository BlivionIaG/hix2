//! Shared dynamic prefill heuristics (Split-KV sizing from hardware CU count and attention geometry).

const std = @import("std");
const hal = @import("../hal/hal.zig");

/// Returns the hardware CU count for `dev_idx` derived from `simdCount / 2`.
/// Falls back to 72 if the HAL reports 0.
pub fn cuCount(device: hal.DeviceHAL, dev_idx: u32) u32 {
    const simd_cnt = device.simdCount(dev_idx);
    return if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
}

/// Computes dynamic Split-KV split count from CU count, query-tile geometry, and key span.
/// Triggers Split-KV (`> 1`) whenever `ceil_div(m_tokens, br) * n_kv < cu_count * target_waves`
/// and `span_blocks >= 2 * min_blocks_per_split`. Returns `1` when splitting is unnecessary.
pub fn computeAttnSplitsWithTarget(
    cu_count: u32,
    m_tokens: u32,
    br: u32,
    n_kv: u32,
    span_keys: u32,
    block_size: u32,
    min_blocks_per_split: u32,
    max_splits: u32,
    target_waves: u32,
) u32 {
    if (m_tokens == 0 or max_splits <= 1) return 1;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    const eff_br: u32 = @max(br, 1);
    const eff_n_kv: u32 = @max(n_kv, 1);
    const eff_blk: u32 = @max(block_size, 1);
    const eff_min_blks: u32 = @max(min_blocks_per_split, 1);
    const eff_waves: u32 = @max(target_waves, 1);

    const q_tiles: u32 = (m_tokens + eff_br - 1) / eff_br;
    const base_ctas: u32 = @max(@as(u32, 1), q_tiles * eff_n_kv);
    const target_ctas: u32 = eff_cu * eff_waves;
    if (base_ctas >= target_ctas) return 1;

    const span_blocks: u32 = (span_keys + eff_blk - 1) / eff_blk;
    if (span_blocks < 2 * eff_min_blks) return 1;

    const cu_splits: u32 = (target_ctas + base_ctas - 1) / base_ctas;
    const work_splits: u32 = span_blocks / eff_min_blks;
    const splits: u32 = @min(max_splits, @min(cu_splits, work_splits));
    return @max(@as(u32, 1), splits);
}

/// Default dynamic Split-KV heuristic targeting 1 full CU wave of fat Q-tiled CTAs.
pub fn computeAttnSplits(
    cu_count: u32,
    m_tokens: u32,
    br: u32,
    n_kv: u32,
    span_keys: u32,
    block_size: u32,
    min_blocks_per_split: u32,
    max_splits: u32,
) u32 {
    return computeAttnSplitsWithTarget(
        cu_count,
        m_tokens,
        br,
        n_kv,
        span_keys,
        block_size,
        min_blocks_per_split,
        max_splits,
        1,
    );
}

test "computeAttnSplits scales with CU count and suppresses split when Q-tiles saturate CUs" {
    // Qwen4 V620 (72 CUs), BR=4, h_kv=2, block_size=16, min_blocks_per_split=4 (64 keys), max_splits=32
    // M=8 -> q_tiles=2, base_ctas=4 < 72, span=2048 (128 blocks): cu_splits=18, work_splits=32 -> 18
    try std.testing.expectEqual(@as(u32, 18), computeAttnSplits(72, 8, 4, 2, 2048, 16, 4, 32));
    // M=16 -> base_ctas=8 < 72 -> cu_splits=9 -> 9
    try std.testing.expectEqual(@as(u32, 9), computeAttnSplits(72, 16, 4, 2, 2048, 16, 4, 32));
    // M=32 -> base_ctas=16 < 72 -> cu_splits=5 -> 5
    try std.testing.expectEqual(@as(u32, 5), computeAttnSplits(72, 32, 4, 2, 2048, 16, 4, 32));
    // M=256 -> base_ctas=128 >= 72 -> 1 (no split)
    try std.testing.expectEqual(@as(u32, 1), computeAttnSplits(72, 256, 4, 2, 2048, 16, 4, 32));
    // TP=2 (h_kv=1) at M=256 -> base_ctas=64 < 72 -> splits=2
    try std.testing.expectEqual(@as(u32, 2), computeAttnSplits(72, 256, 4, 1, 2048, 16, 4, 32));
    // XTX (96 CUs) at M=128, h_kv=2 -> base_ctas=64 < 96 -> splits=2
    try std.testing.expectEqual(@as(u32, 2), computeAttnSplits(96, 128, 4, 2, 2048, 16, 4, 32));
    // Short span (< 2 * min_blocks_per_split) suppresses split
    try std.testing.expectEqual(@as(u32, 1), computeAttnSplits(72, 8, 4, 2, 96, 16, 4, 32));
    // Target 2 waves doubles target CTAs
    try std.testing.expectEqual(@as(u32, 18), computeAttnSplitsWithTarget(72, 16, 4, 2, 2048, 16, 4, 32, 2));
}
