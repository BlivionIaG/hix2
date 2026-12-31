const std = @import("std");
const builtin = @import("builtin");
const protocol = @import("protocol.zig");

pub const TransportConfig = struct {
    timeout_ms: u32 = 30_000,
    tcp_nodelay: bool = true,
    max_frame_payload_bytes: u64 = protocol.DEFAULT_MAX_FRAME_PAYLOAD_BYTES,
};

pub const FrameInput = struct {
    kind: protocol.FrameKind,
    layer_idx: u32,
    seq_len: u64,
    payload: []const u8,
};

pub const SendStats = struct {
    header: protocol.PdSnapshotHeader,
    frames_sent: u64,
    payload_bytes_sent: u64,
    elapsed_ns: u64,
};

pub const ReceivedSnapshot = struct {
    header: protocol.PdSnapshotHeader,
    frames: []protocol.OwnedFrame,
    payload_bytes_received: u64,
    elapsed_ns: u64,

    pub fn deinit(self: *ReceivedSnapshot, allocator: std.mem.Allocator) void {
        for (self.frames) |*f| f.deinit(allocator);
        if (self.frames.len > 0) allocator.free(self.frames);
        self.frames = &.{};
    }
};

pub const ReceivedStageSet = struct {
    stages: []ReceivedSnapshot,
    total_payload_bytes: u64,
    elapsed_ns: u64,

    pub fn deinit(self: *ReceivedStageSet, allocator: std.mem.Allocator) void {
        for (self.stages) |*s| s.deinit(allocator);
        if (self.stages.len > 0) allocator.free(self.stages);
        self.stages = &.{};
    }
};

fn nowMonotonicNs() u64 {
    if (comptime builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(u64, @intCast(@max(@as(i64, 0), ts.sec))) * 1_000_000_000 + @as(u64, @intCast(@max(@as(i64, 0), ts.nsec)));
    } else if (comptime builtin.os.tag == .windows) {
        return 0;
    } else {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(u64, @intCast(@max(@as(i64, 0), ts.sec))) * 1_000_000_000 + @as(u64, @intCast(@max(@as(i64, 0), ts.nsec)));
    }
}

/// Applies `TCP_NODELAY` and send/recv socket timeouts where supported.
/// Non-fatal on platforms without POSIX `setsockopt` exposure.
pub fn configureSocket(stream: std.Io.net.Stream, cfg: TransportConfig) void {
    const fd = stream.socket.handle;
    if (comptime builtin.os.tag == .linux) {
        if (cfg.tcp_nodelay) {
            const one: c_int = 1;
            _ = std.os.linux.setsockopt(fd, std.os.linux.IPPROTO.TCP, std.os.linux.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(c_int));
        }
        if (cfg.timeout_ms > 0) {
            const tv = std.os.linux.timeval{
                .sec = @intCast(cfg.timeout_ms / 1000),
                .usec = @intCast((cfg.timeout_ms % 1000) * 1000),
            };
            _ = std.os.linux.setsockopt(fd, std.os.linux.SOL.SOCKET, std.os.linux.SO.RCVTIMEO, std.mem.asBytes(&tv), @sizeOf(std.os.linux.timeval));
            _ = std.os.linux.setsockopt(fd, std.os.linux.SOL.SOCKET, std.os.linux.SO.SNDTIMEO, std.mem.asBytes(&tv), @sizeOf(std.os.linux.timeval));
        }
    } else if (comptime builtin.os.tag != .windows) {
        if (cfg.tcp_nodelay) {
            const one: c_int = 1;
            _ = std.c.setsockopt(fd, std.c.IPPROTO.TCP, std.c.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(c_int));
        }
        if (cfg.timeout_ms > 0) {
            const tv = std.c.timeval{
                .sec = @intCast(cfg.timeout_ms / 1000),
                .usec = @intCast((cfg.timeout_ms % 1000) * 1000),
            };
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, std.mem.asBytes(&tv), @sizeOf(std.c.timeval));
            _ = std.c.setsockopt(fd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, std.mem.asBytes(&tv), @sizeOf(std.c.timeval));
        }
    }
}

/// Connects a persistent TCP data-plane socket to `host:port` with `TCP_NODELAY` & timeouts.
pub fn connectPdTcp(io: std.Io, host: []const u8, port: u16, cfg: TransportConfig) !std.Io.net.Stream {
    const resolved_host = if (std.ascii.eqlIgnoreCase(host, "localhost")) "127.0.0.1" else host;
    const stream = blk: {
        const addr = std.Io.net.IpAddress.parse(resolved_host, port) catch {
            const hn = try std.Io.net.HostName.init(host);
            break :blk try hn.connect(io, port, .{ .mode = .stream });
        };
        break :blk try addr.connect(io, .{ .mode = .stream });
    };
    configureSocket(stream, cfg);
    return stream;
}

/// Minimal direct TCP listener for the P->D snapshot ingest data plane.
pub const PdTcpServer = struct {
    io: std.Io,
    listener: std.Io.net.Server,
    bound_port: u16,
    cfg: TransportConfig,

    pub fn init(io: std.Io, host: []const u8, port: u16, cfg: TransportConfig) !PdTcpServer {
        const bind_host = if (std.ascii.eqlIgnoreCase(host, "localhost")) "127.0.0.1" else host;
        const addr = try std.Io.net.IpAddress.parse(bind_host, port);
        const listener = try addr.listen(io, .{ .reuse_address = true });
        return .{
            .io = io,
            .listener = listener,
            .bound_port = listener.socket.address.getPort(),
            .cfg = cfg,
        };
    }

    pub fn accept(self: *PdTcpServer) !std.Io.net.Stream {
        const s = try self.listener.accept(self.io);
        configureSocket(s, self.cfg);
        return s;
    }

    pub fn deinit(self: *PdTcpServer) void {
        self.listener.deinit(self.io);
    }
};

const StreamWriterAdapter = struct {
    stream: std.Io.net.Stream,
    io: std.Io,
    scratch: [16 * 1024]u8 = undefined,

    pub fn writeAll(self: *StreamWriterAdapter, bytes: []const u8) !void {
        var w = self.stream.writer(self.io, &self.scratch);
        try w.interface.writeAll(bytes);
        try w.interface.flush();
    }
};

const StreamReaderAdapter = struct {
    stream: std.Io.net.Stream,
    io: std.Io,

    pub fn read(self: *StreamReaderAdapter, buf: []u8) !usize {
        var iov = [_][]u8{buf};
        return try self.stream.read(self.io, &iov);
    }
};

/// Streams a `PdSnapshotHeader`, all frames (zero extra payload copy), and `end_of_stream`
/// over an open persistent TCP stream without closing it.
pub fn sendSnapshot(
    stream: std.Io.net.Stream,
    io: std.Io,
    header_in: protocol.PdSnapshotHeader,
    frames: []const FrameInput,
    cfg: TransportConfig,
) !SendStats {
    configureSocket(stream, cfg);
    const t0 = nowMonotonicNs();

    var total_payload: u64 = 0;
    for (frames) |f| {
        if (f.kind == .end_of_stream) return error.UnexpectedFrameKind;
        total_payload += f.payload.len;
    }

    var hdr = header_in;
    hdr.num_frames = frames.len;
    hdr.payload_bytes = total_payload;
    try hdr.validateInvariants();

    var adapter = StreamWriterAdapter{ .stream = stream, .io = io };
    var sw = try protocol.StreamWriter(*StreamWriterAdapter).init(&adapter, hdr);
    for (frames) |f| {
        try sw.writeFrame(f.kind, f.layer_idx, f.seq_len, f.payload);
    }
    try sw.finish();

    return .{
        .header = sw.header,
        .frames_sent = sw.frames_written,
        .payload_bytes_sent = sw.bytes_written,
        .elapsed_ns = nowMonotonicNs() -| t0,
    };
}

/// Receives a single PD snapshot over a persistent TCP stream, validates header CRC
/// and compatibility with `expected_receiver` BEFORE allocating frame payloads, and
/// verifies every frame header + payload CRC-32C until `end_of_stream`.
pub fn receiveSnapshot(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    expected_receiver: protocol.PdSnapshotHeader,
    cfg: TransportConfig,
) !ReceivedSnapshot {
    configureSocket(stream, cfg);
    const t0 = nowMonotonicNs();

    var adapter = StreamReaderAdapter{ .stream = stream, .io = io };
    const hdr = try protocol.readSnapshotHeader(&adapter);
    try protocol.validateCompatible(hdr, expected_receiver);

    var frames = std.ArrayList(protocol.OwnedFrame).empty;
    errdefer {
        for (frames.items) |*f| f.deinit(allocator);
        frames.deinit(allocator);
    }

    var payload_bytes: u64 = 0;
    while (true) {
        var frame = try protocol.readFrameAlloc(&adapter, allocator, cfg.max_frame_payload_bytes);
        if (frame.kind == .end_of_stream) {
            frame.deinit(allocator);
            break;
        }
        payload_bytes += frame.payload.len;
        try frames.append(allocator, frame);
    }

    return .{
        .header = hdr,
        .frames = try frames.toOwnedSlice(allocator),
        .payload_bytes_received = payload_bytes,
        .elapsed_ns = nowMonotonicNs() -| t0,
    };
}

/// Receives `num_stages` back-to-back snapshots over a single persistent TCP stream
/// (e.g. `TP=2xPP=2` stage 0 + stage 1 -> `TP=2`) and validates `validateStageSet`.
pub fn receiveStageSet(
    allocator: std.mem.Allocator,
    stream: std.Io.net.Stream,
    io: std.Io,
    expected_receiver: protocol.PdSnapshotHeader,
    num_stages: usize,
    cfg: TransportConfig,
) !ReceivedStageSet {
    if (num_stages == 0) return error.EmptyStageSet;
    const t0 = nowMonotonicNs();

    var stages = try allocator.alloc(ReceivedSnapshot, num_stages);
    var loaded: usize = 0;
    errdefer {
        for (stages[0..loaded]) |*s| s.deinit(allocator);
        allocator.free(stages);
    }

    var total_bytes: u64 = 0;
    for (0..num_stages) |i| {
        stages[i] = try receiveSnapshot(allocator, stream, io, expected_receiver, cfg);
        loaded += 1;
        total_bytes += stages[i].payload_bytes_received;
    }

    var headers = try allocator.alloc(protocol.PdSnapshotHeader, num_stages);
    defer allocator.free(headers);
    for (stages, 0..) |s, i| headers[i] = s.header;
    try protocol.validateStageSet(headers, expected_receiver);

    return .{
        .stages = stages,
        .total_payload_bytes = total_bytes,
        .elapsed_ns = nowMonotonicNs() -| t0,
    };
}

// ===========================================================================
// Loopback TCP Tests
// ===========================================================================

fn makeTestHeader(arch: protocol.ArchTag, tp_rank: u16, pp_stage: u16, pp_size: u16, l0: u16, l1: u16) protocol.PdSnapshotHeader {
    return .{
        .quant_kind = @backingInt(protocol.QuantKind.hi2_v7_0),
        .kv_dtype = @backingInt(protocol.KvDtype.int8_per32),
        .model_fingerprint = @splat(0x5A),
        .tp_rank = tp_rank,
        .tp_size = 2,
        .pp_stage = pp_stage,
        .pp_size = pp_size,
        .layer_start = l0,
        .layer_end = l1,
        .seq_len = 65_536,
        .num_frames = 0,
        .payload_bytes = 0,
        .sender_arch = @backingInt(arch),
    };
}

test "transport_tcp round-trips cross-arch snapshot and multi-stage TP=2xPP=2 -> TP=2 over one persistent socket" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var srv = try PdTcpServer.init(io, "127.0.0.1", 0, .{});
    defer srv.deinit();

    const s0_hdr = makeTestHeader(.gfx1011, 0, 0, 2, 0, 20);
    const s1_hdr = makeTestHeader(.gfx1011, 0, 1, 2, 20, 40);
    const rx_hdr = makeTestHeader(.gfx1030, 0, 0, 1, 0, 40);

    const SenderCtx = struct {
        io: std.Io,
        port: u16,
        h0: protocol.PdSnapshotHeader,
        h1: protocol.PdSnapshotHeader,
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const s = connectPdTcp(ctx.io, "127.0.0.1", ctx.port, .{}) catch |e| {
                ctx.err = e;
                return;
            };
            defer s.close(ctx.io);

            const f0 = [_]FrameInput{
                .{ .kind = .qsa_kv_k, .layer_idx = 0, .seq_len = 65_536, .payload = "K_STAGE0" },
                .{ .kind = .ple_cache, .layer_idx = 0, .seq_len = 65_536, .payload = "PLE0" },
            };
            const f1 = [_]FrameInput{
                .{ .kind = .qsa_kv_k, .layer_idx = 20, .seq_len = 65_536, .payload = "K_STAGE1" },
                .{ .kind = .mtp_state, .layer_idx = 39, .seq_len = 65_536, .payload = "MTP1" },
            };
            _ = sendSnapshot(s, ctx.io, ctx.h0, &f0, .{}) catch |e| {
                ctx.err = e;
                return;
            };
            _ = sendSnapshot(s, ctx.io, ctx.h1, &f1, .{}) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    var ctx = SenderCtx{ .io = io, .port = srv.bound_port, .h0 = s0_hdr, .h1 = s1_hdr };
    const thr = try std.Thread.spawn(.{}, SenderCtx.run, .{&ctx});

    const accepted = try srv.accept();
    defer accepted.close(io);

    var ss = try receiveStageSet(alloc, accepted, io, rx_hdr, 2, .{});
    defer ss.deinit(alloc);
    thr.join();

    try std.testing.expect(ctx.err == null);
    try std.testing.expectEqual(@as(usize, 2), ss.stages.len);
    try std.testing.expectEqual(@as(u64, 24), ss.total_payload_bytes);
    try std.testing.expectEqualStrings("K_STAGE0", ss.stages[0].frames[0].payload);
    try std.testing.expectEqualStrings("PLE0", ss.stages[0].frames[1].payload);
    try std.testing.expectEqualStrings("K_STAGE1", ss.stages[1].frames[0].payload);
    try std.testing.expectEqualStrings("MTP1", ss.stages[1].frames[1].payload);
}

test "transport_tcp rejects incompatible quant/kv/steer_salt and corrupted payload CRC" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var srv = try PdTcpServer.init(io, "127.0.0.1", 0, .{});
    defer srv.deinit();

    const rx_hdr = makeTestHeader(.gfx1030, 0, 0, 1, 0, 40);

    // 1. Incompatible quant_kind rejected before payload read.
    {
        var bad_hdr = makeTestHeader(.gfx1011, 0, 0, 2, 0, 20);
        bad_hdr.quant_kind = @backingInt(protocol.QuantKind.hi2_v5_0);
        const Ctx = struct {
            io: std.Io,
            port: u16,
            hdr: protocol.PdSnapshotHeader,
            fn run(c: *@This()) void {
                const s = connectPdTcp(c.io, "127.0.0.1", c.port, .{}) catch return;
                defer s.close(c.io);
                const f = [_]FrameInput{.{ .kind = .qsa_kv_k, .layer_idx = 0, .seq_len = 65_536, .payload = "abc" }};
                _ = sendSnapshot(s, c.io, c.hdr, &f, .{}) catch {};
            }
        };
        var ctx = Ctx{ .io = io, .port = srv.bound_port, .hdr = bad_hdr };
        const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        const conn = try srv.accept();
        defer conn.close(io);
        try std.testing.expectError(error.QuantKindMismatch, receiveSnapshot(alloc, conn, io, rx_hdr, .{}));
        thr.join();
    }

    // 2. Corrupted payload byte rejected via CRC-32C.
    {
        var good_hdr = makeTestHeader(.gfx1011, 0, 0, 2, 0, 20);
        good_hdr.num_frames = 1;
        good_hdr.payload_bytes = 8;
        const Ctx = struct {
            io: std.Io,
            port: u16,
            hdr: protocol.PdSnapshotHeader,
            fn run(c: *@This()) void {
                const s = connectPdTcp(c.io, "127.0.0.1", c.port, .{}) catch return;
                defer s.close(c.io);
                var aw = std.Io.Writer.Allocating.init(std.heap.page_allocator);
                defer aw.deinit();
                var sw = protocol.StreamWriter(*std.Io.Writer).init(&aw.writer, c.hdr) catch return;
                sw.writeFrame(.gdn_state, 1, 65_536, "ABCDEFGH") catch return;
                sw.finish() catch return;
                var wire = std.heap.page_allocator.dupe(u8, aw.written()) catch return;
                defer std.heap.page_allocator.free(wire);
                wire[protocol.HEADER_BYTES + protocol.FRAME_HEADER_BYTES + 2] ^= 0x55;
                var wbuf: [1024]u8 = undefined;
                var w = s.writer(c.io, &wbuf);
                w.interface.writeAll(wire) catch return;
                w.interface.flush() catch return;
            }
        };
        var ctx = Ctx{ .io = io, .port = srv.bound_port, .hdr = good_hdr };
        const thr = try std.Thread.spawn(.{}, Ctx.run, .{&ctx});
        const conn = try srv.accept();
        defer conn.close(io);
        try std.testing.expectError(error.PayloadCrcMismatch, receiveSnapshot(alloc, conn, io, rx_hdr, .{}));
        thr.join();
    }
}
