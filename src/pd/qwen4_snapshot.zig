const std = @import("std");
const protocol = @import("protocol.zig");
const transport_tcp = @import("transport_tcp.zig");

/// Raw per-layer snapshot view for one Qwen4 PP stage on a single TP rank.
///
/// Mirrors the exact contiguous groups captured by `VramQwen4PrefixSnapshot`
/// (`src/model/qwen4/weights.zig`) plus raw `KvPager` K/V/scale blocks so
/// `TP=2xPP=2 -> TP=2` streams 1:1 with zero CPU repacking.
pub const LayerFrameRef = struct {
    kind: protocol.FrameKind,
    layer_idx: u32,
    bytes: []const u8,
};

pub const Qwen4StageSnapshot = struct {
    model_fingerprint: [16]u8,
    quant_kind: protocol.QuantKind,
    kv_dtype: protocol.KvDtype,
    tp_rank: u16,
    tp_size: u16,
    pp_stage: u16,
    pp_size: u16,
    layer_start: u16,
    layer_end: u16,
    seq_len: u64,
    steer_salt: [16]u8 = @splat(0),
    token_hash: u64 = 0,
    sender_arch: protocol.ArchTag = .unknown,
    /// Ordered raw frames belonging to this PP stage (QSA K/V/scales, GDN conv/state,
    /// PLE conv cache, optional MTP state).
    frames: []const LayerFrameRef,

    pub fn buildHeader(self: Qwen4StageSnapshot) protocol.PdSnapshotHeader {
        var total_bytes: u64 = 0;
        for (self.frames) |f| total_bytes += f.bytes.len;
        return .{
            .quant_kind = @backingInt(self.quant_kind),
            .kv_dtype = @backingInt(self.kv_dtype),
            .model_fingerprint = self.model_fingerprint,
            .tp_rank = self.tp_rank,
            .tp_size = self.tp_size,
            .pp_stage = self.pp_stage,
            .pp_size = self.pp_size,
            .layer_start = self.layer_start,
            .layer_end = self.layer_end,
            .seq_len = self.seq_len,
            .num_frames = self.frames.len,
            .payload_bytes = total_bytes,
            .steer_salt = self.steer_salt,
            .token_hash = self.token_hash,
            .sender_arch = @backingInt(self.sender_arch),
        };
    }

    pub fn buildReceiverHeader(self: Qwen4StageSnapshot, receiver_arch: protocol.ArchTag, total_layers: u16) protocol.PdSnapshotHeader {
        var h = self.buildHeader();
        h.pp_stage = 0;
        h.pp_size = 1;
        h.layer_start = 0;
        h.layer_end = total_layers;
        h.sender_arch = @backingInt(receiver_arch);
        h.num_frames = 0;
        h.payload_bytes = 0;
        return h;
    }
};

/// Estimates Qwen4's per-TP-rank `VramQwen4PrefixSnapshot` fixed + compressed
/// state payload sizes (mirroring `weights.VramQwen4PrefixSnapshot.estimatePoolBytesTp`).
pub const Qwen4PrefixBytes = struct {
    ple_conv_bytes: u64,
    gdn_conv_bytes: u64,
    gdn_rec_bytes: u64,
    qsa_ring_bytes: u64,
    qsa_comp_bytes: u64,
    total_fixed_bytes: u64,
};

pub fn estimateQwen4PrefixBytes(
    hidden_size: u64,
    hc_count: u64,
    c_gdn_local: u64,
    h_v_local: u64,
    d_k: u64,
    d_v: u64,
    indexer_head_dim: u64,
    indexer_compress_ratio: u64,
    ple_conv_kernel: u64,
    ngram_size: u64,
    gdn_conv_kernel: u64,
    num_ple: u64,
    num_gdn: u64,
    num_qsa: u64,
    seq_len: u64,
) Qwen4PrefixBytes {
    const i_comp = @max(@as(u64, 1), indexer_compress_ratio);
    const ple_k_m1_dil = @max(@as(u64, 1), ple_conv_kernel -| 1) * @max(@as(u64, 1), ngram_size);
    const gdn_k_m1 = @max(@as(u64, 1), gdn_conv_kernel -| 1);
    const hch = hc_count * hidden_size;

    const ple_conv = num_ple * hch * ple_k_m1_dil * 2;
    const gdn_conv = num_gdn * c_gdn_local * gdn_k_m1 * 2;
    const gdn_rec = num_gdn * h_v_local * d_v * d_k * 4;
    const qsa_ring = num_qsa * i_comp * indexer_head_dim * 2;
    const qsa_comp = num_qsa * ((seq_len + i_comp - 1) / i_comp) * indexer_head_dim * 2;

    return .{
        .ple_conv_bytes = ple_conv,
        .gdn_conv_bytes = gdn_conv,
        .gdn_rec_bytes = gdn_rec,
        .qsa_ring_bytes = qsa_ring,
        .qsa_comp_bytes = qsa_comp,
        .total_fixed_bytes = ple_conv + gdn_conv + gdn_rec + qsa_ring,
    };
}

/// Streams a single Qwen4 PP stage snapshot over `stream` with zero repacking.
pub fn sendQwen4Stage(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    stage: Qwen4StageSnapshot,
    cfg: transport_tcp.TransportConfig,
) !transport_tcp.SendStats {
    const frame_inputs = try allocator.alloc(transport_tcp.FrameInput, stage.frames.len);
    defer allocator.free(frame_inputs);
    for (stage.frames, 0..) |f, i| {
        frame_inputs[i] = .{
            .kind = f.kind,
            .layer_idx = f.layer_idx,
            .seq_len = stage.seq_len,
            .payload = f.bytes,
        };
    }
    return try transport_tcp.sendSnapshot(stream, io, stage.buildHeader(), frame_inputs, cfg);
}

/// Merged zero-repack Qwen4 snapshot covering `[0, total_layers)` for a single `tp_rank`.
pub const MergedQwen4Snapshot = struct {
    stage_set: transport_tcp.ReceivedStageSet,
    /// Flat view over all received frames sorted by `(layer_idx, frame_kind)` across stages.
    merged_frames: []const protocol.OwnedFrame,

    pub fn deinit(self: *MergedQwen4Snapshot, allocator: std.mem.Allocator) void {
        if (self.merged_frames.len > 0) allocator.free(self.merged_frames);
        self.stage_set.deinit(allocator);
    }

    pub fn findFrame(self: *const MergedQwen4Snapshot, kind: protocol.FrameKind, layer_idx: u32) ?[]const u8 {
        for (self.merged_frames) |f| {
            if (f.kind == kind and f.header.layer_idx == layer_idx) return f.payload;
        }
        return null;
    }
};

fn frameLessThan(_: void, a: protocol.OwnedFrame, b: protocol.OwnedFrame) bool {
    if (a.header.layer_idx != b.header.layer_idx) return a.header.layer_idx < b.header.layer_idx;
    return a.header.kind < b.header.kind;
}

/// Receives `num_stages` PP stages for one `tp_rank` over a persistent TCP stream,
/// enforces `validateStageSet`, and merges them cleanly with zero payload repacking.
pub fn receiveMergedQwen4Snapshot(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    expected_receiver: protocol.PdSnapshotHeader,
    num_stages: usize,
    cfg: transport_tcp.TransportConfig,
) !MergedQwen4Snapshot {
    var stage_set = try transport_tcp.receiveStageSet(allocator, stream, io, expected_receiver, num_stages, cfg);
    errdefer stage_set.deinit(allocator);

    var total_frames: usize = 0;
    for (stage_set.stages) |s| total_frames += s.frames.len;

    const merged = try allocator.alloc(protocol.OwnedFrame, total_frames);
    errdefer allocator.free(merged);
    var cursor: usize = 0;
    for (stage_set.stages) |s| {
        for (s.frames) |f| {
            merged[cursor] = f;
            cursor += 1;
        }
    }
    std.mem.sort(protocol.OwnedFrame, merged, {}, frameLessThan);

    return .{
        .stage_set = stage_set,
        .merged_frames = merged,
    };
}

// ===========================================================================
// Tests
// ===========================================================================

test "estimateQwen4PrefixBytes matches Qwen4-35B-A3B geometry" {
    // 10 QSA + 30 GDN + 1 PLE, TP=2 (h_v_local=16, d_k=d_v=128)
    const b = estimateQwen4PrefixBytes(2048, 4, 2048, 16, 128, 128, 128, 4, 4, 3, 4, 1, 30, 10, 65_536);
    try std.testing.expect(b.ple_conv_bytes > 0);
    try std.testing.expect(b.gdn_conv_bytes > 0);
    try std.testing.expectEqual(@as(u64, 30 * 16 * 128 * 128 * 4), b.gdn_rec_bytes);
    try std.testing.expectEqual(@as(u64, 10 * 16_384 * 128 * 2), b.qsa_comp_bytes);
}

test "qwen4_snapshot round-trips TP=2xPP=2 (gfx1011) -> TP=2 (gfx1030) zero-repack 2-stage merge" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var srv = try transport_tcp.PdTcpServer.init(io, "127.0.0.1", 0, .{});
    defer srv.deinit();

    const s0_frames = [_]LayerFrameRef{
        .{ .kind = .ple_cache, .layer_idx = 0, .bytes = "PLE_CONV_RAW" },
        .{ .kind = .qsa_kv_k, .layer_idx = 3, .bytes = "QSA_K_L3_RANK1" },
        .{ .kind = .qsa_kv_v, .layer_idx = 3, .bytes = "QSA_V_L3_RANK1" },
        .{ .kind = .qsa_kv_scales, .layer_idx = 3, .bytes = "QSA_SC_L3" },
        .{ .kind = .gdn_conv, .layer_idx = 1, .bytes = "GDN_C_L1" },
        .{ .kind = .gdn_state, .layer_idx = 1, .bytes = "GDN_S_L1" },
    };
    const s1_frames = [_]LayerFrameRef{
        .{ .kind = .qsa_kv_k, .layer_idx = 23, .bytes = "QSA_K_L23_RANK1" },
        .{ .kind = .qsa_kv_v, .layer_idx = 23, .bytes = "QSA_V_L23_RANK1" },
        .{ .kind = .gdn_state, .layer_idx = 21, .bytes = "GDN_S_L21" },
        .{ .kind = .mtp_state, .layer_idx = 39, .bytes = "MTP_L39_RANK1" },
    };

    const s0 = Qwen4StageSnapshot{
        .model_fingerprint = @splat(0x4E),
        .quant_kind = .hi2_v7_0,
        .kv_dtype = .int8_per32,
        .tp_rank = 1,
        .tp_size = 2,
        .pp_stage = 0,
        .pp_size = 2,
        .layer_start = 0,
        .layer_end = 20,
        .seq_len = 262_144,
        .sender_arch = .gfx1011,
        .frames = &s0_frames,
    };
    const s1 = Qwen4StageSnapshot{
        .model_fingerprint = @splat(0x4E),
        .quant_kind = .hi2_v7_0,
        .kv_dtype = .int8_per32,
        .tp_rank = 1,
        .tp_size = 2,
        .pp_stage = 1,
        .pp_size = 2,
        .layer_start = 20,
        .layer_end = 40,
        .seq_len = 262_144,
        .sender_arch = .gfx1011,
        .frames = &s1_frames,
    };
    const rx_hdr = s0.buildReceiverHeader(.gfx1030, 40);

    const SenderCtx = struct {
        io: std.Io,
        port: u16,
        st0: Qwen4StageSnapshot,
        st1: Qwen4StageSnapshot,
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const s = transport_tcp.connectPdTcp(ctx.io, "127.0.0.1", ctx.port, .{}) catch |e| {
                ctx.err = e;
                return;
            };
            defer s.close(ctx.io);
            _ = sendQwen4Stage(std.heap.page_allocator, s, ctx.io, ctx.st0, .{}) catch |e| {
                ctx.err = e;
                return;
            };
            _ = sendQwen4Stage(std.heap.page_allocator, s, ctx.io, ctx.st1, .{}) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    var ctx = SenderCtx{ .io = io, .port = srv.bound_port, .st0 = s0, .st1 = s1 };
    const thr = try std.Thread.spawn(.{}, SenderCtx.run, .{&ctx});
    const accepted = try srv.accept();
    defer accepted.close(io);

    var merged = try receiveMergedQwen4Snapshot(alloc, accepted, io, rx_hdr, 2, .{});
    defer merged.deinit(alloc);
    thr.join();

    try std.testing.expect(ctx.err == null);
    try std.testing.expectEqual(@as(usize, 10), merged.merged_frames.len);
    try std.testing.expectEqualStrings("PLE_CONV_RAW", merged.findFrame(.ple_cache, 0).?);
    try std.testing.expectEqualStrings("QSA_K_L3_RANK1", merged.findFrame(.qsa_kv_k, 3).?);
    try std.testing.expectEqualStrings("QSA_V_L23_RANK1", merged.findFrame(.qsa_kv_v, 23).?);
    try std.testing.expectEqualStrings("GDN_S_L21", merged.findFrame(.gdn_state, 21).?);
    try std.testing.expectEqualStrings("MTP_L39_RANK1", merged.findFrame(.mtp_state, 39).?);
}

test "qwen4_snapshot rejects incompatible steer_salt and kv_dtype" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var srv = try transport_tcp.PdTcpServer.init(io, "127.0.0.1", 0, .{});
    defer srv.deinit();

    const frames = [_]LayerFrameRef{.{ .kind = .qsa_kv_k, .layer_idx = 0, .bytes = "PAYLOAD" }};
    var stage = Qwen4StageSnapshot{
        .model_fingerprint = @splat(0x11),
        .quant_kind = .hi2_v7_0,
        .kv_dtype = .int8_per32,
        .tp_rank = 0,
        .tp_size = 2,
        .pp_stage = 0,
        .pp_size = 1,
        .layer_start = 0,
        .layer_end = 40,
        .seq_len = 131_072,
        .sender_arch = .gfx1011,
        .frames = &frames,
    };
    var rx_hdr = stage.buildReceiverHeader(.gfx1030, 40);
    rx_hdr.setSteerSaltU128(0xABCD);

    const SenderCtx = struct {
        io: std.Io,
        port: u16,
        st: Qwen4StageSnapshot,
        fn run(ctx: *@This()) void {
            const s = transport_tcp.connectPdTcp(ctx.io, "127.0.0.1", ctx.port, .{}) catch return;
            defer s.close(ctx.io);
            _ = sendQwen4Stage(std.heap.page_allocator, s, ctx.io, ctx.st, .{}) catch {};
        }
    };

    var ctx = SenderCtx{ .io = io, .port = srv.bound_port, .st = stage };
    const thr = try std.Thread.spawn(.{}, SenderCtx.run, .{&ctx});
    const accepted = try srv.accept();
    defer accepted.close(io);
    try std.testing.expectError(error.SteerSaltMismatch, receiveMergedQwen4Snapshot(alloc, accepted, io, rx_hdr, 1, .{}));
    thr.join();

    // kv_dtype mismatch
    rx_hdr.setSteerSaltU128(0);
    stage.kv_dtype = .fp16;
    var ctx2 = SenderCtx{ .io = io, .port = srv.bound_port, .st = stage };
    const thr2 = try std.Thread.spawn(.{}, SenderCtx.run, .{&ctx2});
    const accepted2 = try srv.accept();
    defer accepted2.close(io);
    try std.testing.expectError(error.KvDtypeMismatch, receiveMergedQwen4Snapshot(alloc, accepted2, io, rx_hdr, 1, .{}));
    thr2.join();
}
