const std = @import("std");

pub inline fn alignUpU32(val: u32, alignment: u32) u32 {
    const a = @max(@as(u32, 1), alignment);
    return ((val + a - 1) / a) * a;
}

pub inline fn alignDownU32(val: u32, alignment: u32) u32 {
    const a = @max(@as(u32, 1), alignment);
    return (val / a) * a;
}

pub const PrefillChunkInput = struct {
    cu_count: u32,
    tp_world: u32 = 1,
    avail_scratch_vram: u64 = 0,
    scratch_base_bytes: u64 = 0,
    scratch_bytes_per_tok: u64 = 0,
    min_chunk: u32 = 256,
    max_chunk_cap: u32 = 1024,
    align_step: u32 = 64,
};

/// Selects a hardware- and VRAM-bounded prefill `max_chunk`:
///   target_m = alignUp(clamp(cu * 8, min_chunk, max_chunk_cap), align_step)
///   fit_m    = alignDown((avail_scratch_vram -| scratch_base_bytes) / scratch_bytes_per_tok, align_step)
/// Returns `min(target_m, fit_m)` clamped to `>= align_step` so tight-VRAM GPUs
/// never OOM while high-CU / high-VRAM GPUs saturate compute.
pub fn selectPrefillChunk(in: PrefillChunkInput) u32 {
    const step = @max(@as(u32, 1), in.align_step);
    const cu = @max(@as(u32, 1), in.cu_count);
    const min_c = alignUpU32(@max(in.min_chunk, step), step);
    const max_c = @max(min_c, alignDownU32(in.max_chunk_cap, step));
    const raw_target = std.math.clamp(cu *| 8, min_c, max_c);
    const target_m = @min(max_c, alignUpU32(raw_target, step));

    if (in.avail_scratch_vram > 0 and in.scratch_bytes_per_tok > 0) {
        const usable = in.avail_scratch_vram -| in.scratch_base_bytes;
        const max_fit_u64 = @min(@as(u64, max_c), usable / in.scratch_bytes_per_tok);
        const fit_m = alignDownU32(@intCast(max_fit_u64), step);
        return @max(step, @min(target_m, fit_m));
    }
    return target_m;
}

pub const MixedPolicyConfig = struct {
    cu_count: u32,
    tp_world: u32 = 1,
    /// Matrix tile M-granularity (e.g. 32 for HI2 v5 / Qwen4, 64 for FP16 dense GEMM).
    tile_bm: u32,
    /// Maximum total batch tokens `M_tot` before a slower fallback path kicks in
    /// (e.g. 32 for Qwen4 fused HC, or `max_chunk` for FP16 dense models).
    fast_path_max_m: u32,
    max_chunk: u32,
};

/// Dynamic total-token cap for mixed prefill + decode steps.
/// Caps TOTAL `n_decode + n_prefill` to a multiple of `tile_bm`, preventing
/// `tile_bm + n_decode` tile spills and guarding decode ITL via step-latency EMA.
pub const MixedBatchPolicy = struct {
    cfg: MixedPolicyConfig,
    cap_mult: u32,
    max_mult: u32,
    ema_decode_ms: f64 = 0.0,
    ema_mixed_ms: f64 = 0.0,
    decode_samples: u32 = 0,
    mixed_samples: u32 = 0,
    probe_cooldown: u32 = 0,

    pub fn init(cfg: MixedPolicyConfig) MixedBatchPolicy {
        const bm = @max(@as(u32, 1), cfg.tile_bm);
        const max_m = @min(@max(cfg.max_chunk, bm), @max(bm, cfg.fast_path_max_m));
        const max_mult = @max(@as(u32, 1), max_m / bm);
        const eff_cus = @max(@as(u32, 1), cfg.cu_count) *| @max(@as(u32, 1), cfg.tp_world);
        const init_mult: u32 = if (max_mult >= 2 and eff_cus >= 160) 2 else 1;
        return .{
            .cfg = cfg,
            .cap_mult = @min(init_mult, max_mult),
            .max_mult = max_mult,
        };
    }

    /// Total batch token cap (`n_decode + prefill_toks`), aligned to `tile_bm`.
    pub fn mixedTotalCap(self: *const MixedBatchPolicy, n_decode: usize) usize {
        if (n_decode == 0) return self.cfg.max_chunk;
        const bm: usize = @max(@as(usize, 1), self.cfg.tile_bm);
        return @min(@as(usize, self.cfg.max_chunk), @as(usize, self.cap_mult) * bm);
    }

    /// Remaining token budget available for prefill when `n_decode` slots are decoding.
    pub fn prefillBudget(self: *const MixedBatchPolicy, n_decode: usize) usize {
        if (n_decode == 0) return self.cfg.max_chunk;
        const cap = self.mixedTotalCap(n_decode);
        return cap -| n_decode;
    }

    /// Updates decode/mixed step EMAs and adapts `cap_mult` within `[1, max_mult]`.
    pub fn observeStep(self: *MixedBatchPolicy, n_decode: usize, n_prefill: usize, step_ms: f64) void {
        if (n_decode == 0 or step_ms <= 0.0 or !std.math.isFinite(step_ms)) return;
        const alpha: f64 = 0.25;
        if (n_prefill == 0) {
            self.ema_decode_ms = if (self.decode_samples == 0)
                step_ms
            else
                (1.0 - alpha) * self.ema_decode_ms + alpha * step_ms;
            self.decode_samples +|= 1;
            return;
        }
        self.ema_mixed_ms = if (self.mixed_samples == 0)
            step_ms
        else
            (1.0 - alpha) * self.ema_mixed_ms + alpha * step_ms;
        self.mixed_samples +|= 1;

        if (self.ema_decode_ms <= 0.0) return;
        const ema_ratio = self.ema_mixed_ms / self.ema_decode_ms;
        const inst_ratio = step_ms / self.ema_decode_ms;

        if ((ema_ratio > 2.5 or inst_ratio > 3.0) and self.cap_mult > 1) {
            self.cap_mult -= 1;
            self.probe_cooldown = 16;
            return;
        }
        if (self.probe_cooldown > 0) {
            self.probe_cooldown -= 1;
            return;
        }
        if (self.mixed_samples >= 4 and ema_ratio < 1.6 and self.cap_mult < self.max_mult) {
            self.cap_mult += 1;
            self.probe_cooldown = 8;
        }
    }
};

test "selectPrefillChunk scales by CU count and respects VRAM cap" {
    // V620 (72 CUs) with ample scratch budget -> 72 * 8 = 576 (aligned to 64)
    const v620 = selectPrefillChunk(.{
        .cu_count = 72,
        .avail_scratch_vram = 512 * 1024 * 1024,
        .scratch_base_bytes = 16 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 576), v620);

    // Tight 24 GB XTX (96 CUs, raw target 768) bounded by ~260 MiB scratch budget -> 512 (never 1024)
    const xtx_tight = selectPrefillChunk(.{
        .cu_count = 96,
        .avail_scratch_vram = 260 * 1024 * 1024,
        .scratch_base_bytes = 12 * 1024 * 1024,
        .scratch_bytes_per_tok = 480 * 1024,
    });
    try std.testing.expectEqual(@as(u32, 512), xtx_tight);

    // Very small GPU (16 CUs) -> clamped up to min_chunk = 256
    const small_gpu = selectPrefillChunk(.{ .cu_count = 16 });
    try std.testing.expectEqual(@as(u32, 256), small_gpu);

    // Huge GPU (160 CUs) -> clamped to max_chunk_cap = 1024
    const big_gpu = selectPrefillChunk(.{ .cu_count = 160 });
    try std.testing.expectEqual(@as(u32, 1024), big_gpu);
}

test "MixedBatchPolicy prevents BM=32 tile spill and adapts on EMA latency" {
    // Qwen4 HI2 v5: tile_bm=32, fast_path_max_m=32 -> total batch capped strictly at 32
    var q4 = MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 32,
        .fast_path_max_m = 32,
        .max_chunk = 576,
    });
    try std.testing.expectEqual(@as(usize, 32), q4.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 31), q4.prefillBudget(1));
    try std.testing.expectEqual(@as(usize, 30), q4.prefillBudget(2));
    try std.testing.expectEqual(@as(usize, 28), q4.prefillBudget(4));
    try std.testing.expectEqual(@as(usize, 576), q4.prefillBudget(0));

    // Dense FP16 model (Inkling2 / LFM3): tile_bm=64, fast_path_max_m=576
    var dense = MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 64,
        .fast_path_max_m = 576,
        .max_chunk = 576,
    });
    try std.testing.expectEqual(@as(usize, 64), dense.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 63), dense.prefillBudget(1));

    // Fast mixed steps (< 1.6x decode) scale up to 128
    dense.observeStep(1, 0, 10.0);
    for (0..4) |_| dense.observeStep(1, 63, 14.0);
    try std.testing.expectEqual(@as(usize, 128), dense.mixedTotalCap(1));
    try std.testing.expectEqual(@as(usize, 126), dense.prefillBudget(2));

    // Spike (> 3.0x decode) steps down immediately back to 64
    dense.observeStep(1, 127, 45.0);
    try std.testing.expectEqual(@as(usize, 64), dense.mixedTotalCap(1));
}
