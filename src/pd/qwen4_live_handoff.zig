const std = @import("std");
const builtin = @import("builtin");
const protocol = @import("protocol.zig");
const registry = @import("registry.zig");
const transport_tcp = @import("transport_tcp.zig");
const qwen4_snapshot = @import("qwen4_snapshot.zig");

pub const MAX_SESSION_ID_BYTES: usize = 128;
pub const MAX_INGEST_STAGES: usize = 64;
pub const DEFAULT_MAX_SESSIONS: usize = 32;

/// Owned result produced by `EngineOps.prefillAndExport`.
/// `deinit` releases both `frames` and any backing staging buffers.
pub const ExportedPrefill = struct {
    frames: []const qwen4_snapshot.LayerFrameRef,
    seq_len: u64,
    token_hash: u64,
    deinit_ctx: ?*anyopaque = null,
    deinit_fn: ?*const fn (ctx: ?*anyopaque, allocator: std.mem.Allocator) void = null,

    pub fn deinit(self: *ExportedPrefill, allocator: std.mem.Allocator) void {
        if (self.deinit_fn) |f| f(self.deinit_ctx, allocator);
        self.frames = &.{};
    }
};

/// Callback table binding `PdControlState` to a live model runtime
/// (e.g. Qwen4 `Qwen4PrefixSnapshot.saveFromArenaSlot` / `restoreToArenaSlot`
/// plus raw `KvPager` block export/import) or a host-side mock engine.
pub const EngineOps = struct {
    ctx: *anyopaque,
    prefillAndExport: *const fn (
        ctx: *anyopaque,
        allocator: std.mem.Allocator,
        request_body: []const u8,
    ) anyerror!ExportedPrefill,
    importSnapshot: *const fn (
        ctx: *anyopaque,
        snap: *const qwen4_snapshot.MergedQwen4Snapshot,
    ) anyerror!void,
};

pub const StageIdentity = struct {
    model_fingerprint: [16]u8,
    quant_kind: protocol.QuantKind,
    kv_dtype: protocol.KvDtype,
    tp_rank: u16,
    tp_size: u16,
    pp_stage: u16 = 0,
    pp_size: u16 = 1,
    layer_start: u16 = 0,
    layer_end: u16,
    total_layers: u16,
    steer_salt: [16]u8 = @splat(0),
    arch: protocol.ArchTag = .unknown,
};

/// Thread-safe bounded store of received P->D snapshots awaiting phase-2 decode.
pub const SessionStore = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mu: std.Io.Mutex = .init,
    max_sessions: usize = DEFAULT_MAX_SESSIONS,
    map: std.StringHashMap(qwen4_snapshot.MergedQwen4Snapshot),
    order: std.ArrayList([]u8) = .empty,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, max_sessions: usize) SessionStore {
        return .{
            .allocator = allocator,
            .io = io,
            .max_sessions = @max(@as(usize, 1), max_sessions),
            .map = std.StringHashMap(qwen4_snapshot.MergedQwen4Snapshot).init(allocator),
        };
    }

    pub fn deinit(self: *SessionStore) void {
        var it = self.map.iterator();
        while (it.next()) |e| {
            var s = e.value_ptr.*;
            s.deinit(self.allocator);
            self.allocator.free(e.key_ptr.*);
        }
        self.map.deinit();
        self.order.deinit(self.allocator);
    }

    pub fn put(self: *SessionStore, session_id: []const u8, snap_in: qwen4_snapshot.MergedQwen4Snapshot) !void {
        var snap = snap_in;
        errdefer snap.deinit(self.allocator);

        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        if (self.map.fetchRemove(session_id)) |old| {
            var old_snap = old.value;
            old_snap.deinit(self.allocator);
            for (self.order.items, 0..) |k, i| {
                if (std.mem.eql(u8, k, old.key)) {
                    _ = self.order.orderedRemove(i);
                    break;
                }
            }
            self.allocator.free(old.key);
        }

        while (self.order.items.len >= self.max_sessions) {
            const evicted_key = self.order.orderedRemove(0);
            if (self.map.fetchRemove(evicted_key)) |old| {
                var old_snap = old.value;
                old_snap.deinit(self.allocator);
            }
            self.allocator.free(evicted_key);
        }

        const owned_key = try self.allocator.dupe(u8, session_id);
        errdefer self.allocator.free(owned_key);
        try self.map.put(owned_key, snap);
        errdefer _ = self.map.remove(owned_key);
        try self.order.append(self.allocator, owned_key);
    }

    pub fn take(self: *SessionStore, session_id: []const u8) ?qwen4_snapshot.MergedQwen4Snapshot {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);

        const removed = self.map.fetchRemove(session_id) orelse return null;
        for (self.order.items, 0..) |k, i| {
            if (std.mem.eql(u8, k, removed.key)) {
                _ = self.order.orderedRemove(i);
                break;
            }
        }
        self.allocator.free(removed.key);
        return removed.value;
    }

    pub fn count(self: *SessionStore) usize {
        self.mu.lockUncancelable(self.io);
        defer self.mu.unlock(self.io);
        return self.map.count();
    }
};

pub const ParsedHostPort = struct {
    host: []const u8,
    port: u16,
};

pub fn parseHostPort(addr: []const u8) !ParsedHostPort {
    const trimmed = std.mem.trim(u8, addr, " \t\r\n");
    if (trimmed.len == 0) return error.InvalidDecodeAddr;
    if (trimmed[0] == '[') {
        const close_idx = std.mem.indexOfScalar(u8, trimmed, ']') orelse return error.InvalidDecodeAddr;
        const host = trimmed[1..close_idx];
        if (close_idx + 1 >= trimmed.len or trimmed[close_idx + 1] != ':') return error.InvalidDecodeAddr;
        const port = std.fmt.parseInt(u16, trimmed[close_idx + 2 ..], 10) catch return error.InvalidDecodeAddr;
        if (host.len == 0 or port == 0) return error.InvalidDecodeAddr;
        return .{ .host = host, .port = port };
    }
    const colon = std.mem.lastIndexOfScalar(u8, trimmed, ':') orelse return error.InvalidDecodeAddr;
    const host = trimmed[0..colon];
    const port = std.fmt.parseInt(u16, trimmed[colon + 1 ..], 10) catch return error.InvalidDecodeAddr;
    if (host.len == 0 or port == 0) return error.InvalidDecodeAddr;
    return .{ .host = host, .port = port };
}

fn writePreamble(stream: std.Io.net.Stream, io: std.Io, session_id: []const u8, num_stages: u16, seq_len: u64) !void {
    if (session_id.len == 0 or session_id.len > MAX_SESSION_ID_BYTES) return error.InvalidSessionId;
    if (num_stages == 0 or num_stages > MAX_INGEST_STAGES) return error.InvalidStageCount;
    var hdr: [12]u8 = undefined;
    std.mem.writeInt(u16, hdr[0..2], @intCast(session_id.len), .little);
    std.mem.writeInt(u16, hdr[2..4], num_stages, .little);
    std.mem.writeInt(u64, hdr[4..12], seq_len, .little);
    var scratch: [256]u8 = undefined;
    var w = stream.writer(io, &scratch);
    try w.interface.writeAll(&hdr);
    try w.interface.writeAll(session_id);
    try w.interface.flush();
}

fn readExact(stream: std.Io.net.Stream, io: std.Io, dst: []u8) !void {
    var got: usize = 0;
    while (got < dst.len) {
        var iov = [_][]u8{dst[got..]};
        const n = try stream.read(io, &iov);
        if (n == 0) return error.UnexpectedEof;
        got += n;
    }
}

fn readPreamble(stream: std.Io.net.Stream, io: std.Io, id_buf: *[MAX_SESSION_ID_BYTES]u8) !struct { session_id: []const u8, num_stages: usize, seq_len: u64 } {
    var hdr: [12]u8 = undefined;
    try readExact(stream, io, &hdr);
    const id_len = std.mem.readInt(u16, hdr[0..2], .little);
    const num_stages = std.mem.readInt(u16, hdr[2..4], .little);
    const seq_len = std.mem.readInt(u64, hdr[4..12], .little);
    if (id_len == 0 or id_len > MAX_SESSION_ID_BYTES) return error.InvalidSessionId;
    if (num_stages == 0 or num_stages > MAX_INGEST_STAGES) return error.InvalidStageCount;
    try readExact(stream, io, id_buf[0..id_len]);
    return .{ .session_id = id_buf[0..id_len], .num_stages = num_stages, .seq_len = seq_len };
}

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

/// Control-plane + direct TCP data-plane coordinator for a live PD worker.
pub const PdControlState = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    role: registry.WorkerRole,
    identity: StageIdentity,
    ops: EngineOps,
    transport_cfg: transport_tcp.TransportConfig = .{},
    sessions: SessionStore,
    next_session_seq: std.atomic.Value(u64) = .init(1),
    ingest_server: ?transport_tcp.PdTcpServer = null,
    ingest_stop: std.atomic.Value(bool) = .init(false),
    ingest_thr: ?std.Thread = null,
    last_ingest_err: std.atomic.Value(bool) = .init(false),

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        role: registry.WorkerRole,
        identity: StageIdentity,
        ops: EngineOps,
        transport_cfg: transport_tcp.TransportConfig,
        max_sessions: usize,
    ) PdControlState {
        return .{
            .allocator = allocator,
            .io = io,
            .role = role,
            .identity = identity,
            .ops = ops,
            .transport_cfg = transport_cfg,
            .sessions = SessionStore.init(allocator, io, max_sessions),
        };
    }

    pub fn startIngest(self: *PdControlState, bind_host: []const u8, bind_port: u16) !u16 {
        if (self.ingest_server != null) return self.ingest_server.?.bound_port;
        const srv = try transport_tcp.PdTcpServer.init(self.io, bind_host, bind_port, self.transport_cfg);
        self.ingest_server = srv;
        self.ingest_stop.store(false, .release);
        self.ingest_thr = try std.Thread.spawn(.{}, ingestLoop, .{self});
        return srv.bound_port;
    }

    pub fn stopIngest(self: *PdControlState) void {
        if (self.ingest_thr) |thr| {
            self.ingest_stop.store(true, .release);
            if (self.ingest_server) |*srv| {
                // Self-connect wakes blocking `accept()` cleanly without racing close.
                if (transport_tcp.connectPdTcp(self.io, "127.0.0.1", srv.bound_port, .{ .timeout_ms = 500 })) |wake| {
                    wake.close(self.io);
                } else |_| {}
            }
            thr.join();
            self.ingest_thr = null;
        }
        if (self.ingest_server) |*srv| {
            srv.deinit();
            self.ingest_server = null;
        }
    }

    pub fn deinit(self: *PdControlState) void {
        self.stopIngest();
        self.sessions.deinit();
    }

    fn expectedReceiverHeader(self: *const PdControlState, seq_len: u64) protocol.PdSnapshotHeader {
        return .{
            .quant_kind = @backingInt(self.identity.quant_kind),
            .kv_dtype = @backingInt(self.identity.kv_dtype),
            .model_fingerprint = self.identity.model_fingerprint,
            .tp_rank = self.identity.tp_rank,
            .tp_size = self.identity.tp_size,
            .pp_stage = 0,
            .pp_size = 1,
            .layer_start = 0,
            .layer_end = self.identity.total_layers,
            .seq_len = seq_len,
            .num_frames = 0,
            .payload_bytes = 0,
            .steer_salt = self.identity.steer_salt,
            .sender_arch = @backingInt(self.identity.arch),
        };
    }

    fn acceptOne(self: *PdControlState, conn: std.Io.net.Stream) !void {
        transport_tcp.configureSocket(conn, self.transport_cfg);
        var id_buf: [MAX_SESSION_ID_BYTES]u8 = undefined;
        const pre = try readPreamble(conn, self.io, &id_buf);
        const rx_hdr = self.expectedReceiverHeader(pre.seq_len);
        var merged = try qwen4_snapshot.receiveMergedQwen4Snapshot(
            self.allocator,
            conn,
            self.io,
            rx_hdr,
            pre.num_stages,
            self.transport_cfg,
        );
        errdefer merged.deinit(self.allocator);
        try self.sessions.put(pre.session_id, merged);
    }

    fn ingestLoop(self: *PdControlState) void {
        while (!self.ingest_stop.load(.acquire)) {
            const conn = self.ingest_server.?.accept() catch break;
            if (self.ingest_stop.load(.acquire)) {
                conn.close(self.io);
                break;
            }
            self.acceptOne(conn) catch {
                self.last_ingest_err.store(true, .release);
            };
            conn.close(self.io);
        }
    }

    /// Control-plane callback matching `io_uring_http.PdControlHook.prefillExport`.
    /// Parses `{"target_decode_addr":"host:port","request_body":{...}}`, executes
    /// `ops.prefillAndExport`, pushes frames directly over TCP to the decode
    /// worker's ingest port, and returns JSON containing `"session_handle"`.
    pub fn prefillExport(ctx: *anyopaque, allocator: std.mem.Allocator, envelope_body: []const u8) ![]u8 {
        const self: *PdControlState = @ptrCast(@alignCast(ctx));
        if (self.role == .decode) return error.PdRoleDecodeOnly;

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, envelope_body, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidPdEnvelope;
        const root = parsed.value.object;

        const addr_val = root.get("target_decode_addr") orelse return error.MissingDecodeAddr;
        if (addr_val != .string) return error.InvalidDecodeAddr;
        const dst = try parseHostPort(addr_val.string);

        const inner_body: []const u8 = if (root.get("request_body")) |rb| switch (rb) {
            .string => |s| try allocator.dupe(u8, s),
            .object => try std.json.Stringify.valueAlloc(allocator, rb, .{}),
            else => return error.InvalidRequestBody,
        } else try allocator.dupe(u8, envelope_body);
        defer allocator.free(inner_body);

        const t0 = nowMonotonicNs();
        var exported = try self.ops.prefillAndExport(self.ops.ctx, self.allocator, inner_body);
        defer exported.deinit(self.allocator);

        const seq = self.next_session_seq.fetchAdd(1, .monotonic);
        const session_id = try std.fmt.allocPrint(allocator, "pd-{d}-{x}", .{ seq, exported.token_hash });
        defer allocator.free(session_id);

        const stage = qwen4_snapshot.Qwen4StageSnapshot{
            .model_fingerprint = self.identity.model_fingerprint,
            .quant_kind = self.identity.quant_kind,
            .kv_dtype = self.identity.kv_dtype,
            .tp_rank = self.identity.tp_rank,
            .tp_size = self.identity.tp_size,
            .pp_stage = self.identity.pp_stage,
            .pp_size = self.identity.pp_size,
            .layer_start = self.identity.layer_start,
            .layer_end = self.identity.layer_end,
            .seq_len = exported.seq_len,
            .steer_salt = self.identity.steer_salt,
            .token_hash = exported.token_hash,
            .sender_arch = self.identity.arch,
            .frames = exported.frames,
        };

        const stream = try transport_tcp.connectPdTcp(self.io, dst.host, dst.port, self.transport_cfg);
        defer stream.close(self.io);
        try writePreamble(stream, self.io, session_id, 1, exported.seq_len);
        const tx = try qwen4_snapshot.sendQwen4Stage(self.allocator, stream, self.io, stage, self.transport_cfg);

        const tx_ms = @as(f64, @floatFromInt(nowMonotonicNs() -| t0)) / 1_000_000.0;
        return try std.fmt.allocPrint(
            allocator,
            "{{\"session_handle\":\"{s}\",\"cached_tokens\":{d},\"payload_bytes\":{d},\"tx_ms\":{d:.3}}}",
            .{ session_id, exported.seq_len, tx.payload_bytes_sent, tx_ms },
        );
    }

    /// Control-plane callback matching `io_uring_http.PdControlHook.decodeImport`.
    /// Pops `session_handle` from `SessionStore` and restores it via `ops.importSnapshot`.
    pub fn decodeImport(ctx: *anyopaque, session_handle: []const u8) !void {
        const self: *PdControlState = @ptrCast(@alignCast(ctx));
        if (self.role == .prefill) return error.PdRolePrefillOnly;
        var snap = self.sessions.take(session_handle) orelse return error.PdSessionNotFound;
        defer snap.deinit(self.allocator);
        try self.ops.importSnapshot(self.ops.ctx, &snap);
    }
};

// ===========================================================================
// Loopback End-to-End Handoff Test (Mock Prefill -> TCP -> Mock Decode)
// ===========================================================================

test "qwen4_live_handoff streams KV+GDN+QSA+PLE end-to-end and enforces single-use session import" {
    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const MockState = struct {
        imported_count: usize = 0,
        imported_seq_len: u64 = 0,
        matched_all: bool = false,
        expected_frames: []const qwen4_snapshot.LayerFrameRef = &.{},

        fn prefill(ctx: *anyopaque, _: std.mem.Allocator, _: []const u8) anyerror!ExportedPrefill {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return .{
                .frames = self.expected_frames,
                .seq_len = 65_536,
                .token_hash = 0xfeedfacecafebeef,
            };
        }

        fn import(ctx: *anyopaque, snap: *const qwen4_snapshot.MergedQwen4Snapshot) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.imported_count += 1;
            self.imported_seq_len = snap.stage_set.stages[0].header.seq_len;
            var ok = true;
            for (self.expected_frames) |ef| {
                const got = snap.findFrame(ef.kind, ef.layer_idx) orelse {
                    ok = false;
                    break;
                };
                if (!std.mem.eql(u8, got, ef.bytes)) {
                    ok = false;
                    break;
                }
            }
            self.matched_all = ok;
        }
    };

    const frames = [_]qwen4_snapshot.LayerFrameRef{
        .{ .kind = .ple_cache, .layer_idx = 0, .bytes = "PLE_CONV_LIVE_STATE" },
        .{ .kind = .gdn_conv, .layer_idx = 1, .bytes = "GDN_CONV_L1" },
        .{ .kind = .gdn_state, .layer_idx = 1, .bytes = "GDN_REC_L1_F32" },
        .{ .kind = .qsa_kv_k, .layer_idx = 3, .bytes = "QSA_K_BLOCKS_RANK0" },
        .{ .kind = .qsa_kv_v, .layer_idx = 3, .bytes = "QSA_V_BLOCKS_RANK0" },
        .{ .kind = .qsa_kv_scales, .layer_idx = 3, .bytes = "QSA_SCALES_RANK0" },
        .{ .kind = .mtp_state, .layer_idx = 39, .bytes = "MTP_STATE_RANK0" },
    };

    var pre_mock = MockState{ .expected_frames = &frames };
    var dec_mock = MockState{ .expected_frames = &frames };

    const pf_id = StageIdentity{
        .model_fingerprint = @splat(0x4E),
        .quant_kind = .hi2_v7_0,
        .kv_dtype = .int8_per32,
        .tp_rank = 0,
        .tp_size = 2,
        .pp_stage = 0,
        .pp_size = 1,
        .layer_start = 0,
        .layer_end = 40,
        .total_layers = 40,
        .arch = .gfx1011,
    };
    var dec_id = pf_id;
    dec_id.arch = .gfx1030;

    var pf_state = PdControlState.init(
        alloc,
        io,
        .prefill,
        pf_id,
        .{ .ctx = &pre_mock, .prefillAndExport = MockState.prefill, .importSnapshot = MockState.import },
        .{},
        8,
    );
    defer pf_state.deinit();

    var dec_state = PdControlState.init(
        alloc,
        io,
        .decode,
        dec_id,
        .{ .ctx = &dec_mock, .prefillAndExport = MockState.prefill, .importSnapshot = MockState.import },
        .{},
        8,
    );
    defer dec_state.deinit();

    const ingest_port = try dec_state.startIngest("127.0.0.1", 0);

    const env_json = try std.fmt.allocPrint(
        alloc,
        "{{\"target_decode_addr\":\"127.0.0.1:{d}\",\"request_body\":{{\"messages\":[{{\"role\":\"user\",\"content\":\"hello\"}}]}}}}",
        .{ingest_port},
    );
    defer alloc.free(env_json);

    const resp_json = try PdControlState.prefillExport(&pf_state, alloc, env_json);
    defer alloc.free(resp_json);

    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, resp_json, .{});
    defer parsed.deinit();
    const sess_id = parsed.value.object.get("session_handle").?.string;
    try std.testing.expectEqual(@as(i64, 65_536), parsed.value.object.get("cached_tokens").?.integer);

    // Wait briefly for decode ingest thread to finish storing the received snapshot.
    var spins: usize = 0;
    while (dec_state.sessions.count() == 0 and spins < 100) : (spins += 1) {
        io.sleep(.fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expectEqual(@as(usize, 1), dec_state.sessions.count());

    try PdControlState.decodeImport(&dec_state, sess_id);
    try std.testing.expectEqual(@as(usize, 1), dec_mock.imported_count);
    try std.testing.expectEqual(@as(u64, 65_536), dec_mock.imported_seq_len);
    try std.testing.expect(dec_mock.matched_all);

    // Consumed session handle must fail closed on reuse.
    try std.testing.expectError(error.PdSessionNotFound, PdControlState.decodeImport(&dec_state, sess_id));
}
