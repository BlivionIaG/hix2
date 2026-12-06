//! LFM3 text-backbone prefill/decode timing (`--bench-lfm3 --pack-file P [--prefill-len N] [--iters I]`).
//! Compares the tiled prefill path (fused dense GEMM + tiled attention) against the decode kernels.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
}

pub fn runBench(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokens: u32,
    iters: u32,
    out: *std.Io.Writer,
) !void {
    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 12 * 1024 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    const w = try runner.loadWeights(allocator, device, &arena, &pack);
    var rn = try runner.Runner.init(allocator, device, q, sig, k, w, &arena, tokens, tokens + 64);
    const h = try arena.alloc(@as(usize, tokens) * C.hidden * 2, 256);
    const rows = try allocator.alloc(u16, @as(usize, tokens) * C.hidden);
    defer allocator.free(rows);
    for (0..tokens) |t| {
        const id: usize = (t * 7919 + 13) % C.vocab_size;
        try device.copyD2H(std.mem.sliceAsBytes(rows[t * C.hidden ..][0..C.hidden]), arena.buf, w.embed.offset + id * C.hidden * 2);
    }
    try arena.copyIn(device, h, std.mem.sliceAsBytes(rows));
    try out.print("[lfm3-bench] weights+state {d:.2} GiB, {d} tokens\n", .{ @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0), tokens });

    for ([_]bool{ true, false }) |tiled| {
        rn.tiled = tiled;
        try rn.forward(h.va, tokens, 0, null); // warm-up
        var best: f64 = std.math.inf(f64);
        for (0..iters) |_| {
            try arena.copyIn(device, h, std.mem.sliceAsBytes(rows));
            const t0 = std.Io.Timestamp.now(io, .awake);
            try rn.forward(h.va, tokens, 0, null);
            best = @min(best, ms(io, t0));
        }
        try out.print("  {s:<10} prefill {d} tok: {d:.1} ms  ({d:.0} tok/s)\n", .{ if (tiled) "tiled" else "per-row", tokens, best, @as(f64, @floatFromInt(tokens)) * 1000.0 / best });
    }
    rn.tiled = true;
    var dbest: f64 = std.math.inf(f64);
    for (0..iters) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        try rn.forward(h.va, 1, tokens + @as(u32, @intCast(i % 32)), null);
        dbest = @min(dbest, ms(io, t0));
    }
    try out.print("  decode step (ctx {d}): {d:.2} ms ({d:.1} tok/s, backbone only)\n", .{ tokens, dbest, 1000.0 / dbest });
    try out.flush();
}
