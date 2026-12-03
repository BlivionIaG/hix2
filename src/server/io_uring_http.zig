const std = @import("std");
const linux = std.os.linux;
const api = @import("openai_anthropic.zig");
const tok_mod = @import("../loader/tokenizer.zig");
const sched = @import("../sched/continuous_batch.zig");
const decode = @import("../model/inkling2_decode.zig");
const cfg = @import("../model/inkling2_config.zig").Inkling2Config;
const mm = @import("multimodal_decode.zig");

const MAX_CONNS: usize = 32;
const RX_BUF_CAP: usize = 512 * 1024;
const SOCK_TAG_ACCEPT: u64 = 1;
const SOCK_TAG_TIMEOUT: u64 = 2;
const SOCK_TAG_RECV_BASE: u64 = 0x1000;
const SOCK_TAG_SEND_BASE: u64 = 0x2000;

const ConnState = struct {
    in_use: bool = false,
    fd: linux.fd_t = -1,
    rx_buf: []u8 = &.{},
    rx_len: usize = 0,
    recv_armed: bool = false,

    tx_queue: std.ArrayList(u8) = std.ArrayList(u8).empty,
    tx_off: usize = 0,
    send_armed: bool = false,
    close_after_send: bool = false,

    // Active generation metadata
    req_id: u64 = 0,
    route: api.RouteKind = .not_found,
    stream: bool = false,
    model_name: []u8 = &.{},
    stream_text_acc: std.ArrayList(u8) = std.ArrayList(u8).empty,
    stream_dec: ?tok_mod.BpeTokenizer.StreamDecoder = null,
    prompt_tokens_n: usize = 0,
};

pub const HttpParseResult = struct {
    complete: bool = false,
    method: []const u8 = "",
    target: []const u8 = "",
    body: []const u8 = "",
    total_consumed: usize = 0,
    keep_alive: bool = true,
};

pub fn parseHttpRequest(buf: []const u8) !HttpParseResult {
    const hdr_end = std.mem.indexOf(u8, buf, "\r\n\r\n") orelse return .{ .complete = false };
    const hdr = buf[0..hdr_end];
    const first_eol = std.mem.indexOf(u8, hdr, "\r\n") orelse hdr.len;
    const req_line = hdr[0..first_eol];

    const sp1 = std.mem.indexOfScalar(u8, req_line, ' ') orelse return error.MalformedHttp;
    const method = req_line[0..sp1];
    const rest = req_line[sp1 + 1 ..];
    const sp2 = std.mem.indexOfScalar(u8, rest, ' ') orelse return error.MalformedHttp;
    const target = rest[0..sp2];

    var content_len: usize = 0;
    var keep_alive = true;
    var it = std.mem.splitSequence(u8, hdr[first_eol..], "\r\n");
    while (it.next()) |line| {
        if (line.len == 0) continue;
        if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
            const val = std.mem.trim(u8, line["content-length:".len..], " \t");
            content_len = std.fmt.parseInt(usize, val, 10) catch 0;
        } else if (std.ascii.startsWithIgnoreCase(line, "connection:")) {
            const val = std.mem.trim(u8, line["connection:".len..], " \t");
            if (std.ascii.eqlIgnoreCase(val, "close")) keep_alive = false;
        }
    }

    const body_start = hdr_end + 4;
    if (buf.len < body_start + content_len) return .{ .complete = false };

    return .{
        .complete = true,
        .method = method,
        .target = target,
        .body = buf[body_start..][0..content_len],
        .total_consumed = body_start + content_len,
        .keep_alive = keep_alive,
    };
}

fn formatHttpJsonResponse(allocator: std.mem.Allocator, status_line: []const u8, body: []const u8, keep_alive: bool) ![]u8 {
    return try std.fmt.allocPrint(
        allocator,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: {s}\r\n\r\n{s}",
        .{ status_line, body.len, if (keep_alive) "keep-alive" else "close", body },
    );
}

fn formatHttpSseHeader(allocator: std.mem.Allocator) ![]u8 {
    return try allocator.dupe(
        u8,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    );
}

fn appendHttpChunk(allocator: std.mem.Allocator, dst: *std.ArrayList(u8), payload: []const u8) !void {
    if (payload.len == 0) return;
    var len_buf: [32]u8 = undefined;
    const hex = try std.fmt.bufPrint(&len_buf, "{x}\r\n", .{payload.len});
    try dst.appendSlice(allocator, hex);
    try dst.appendSlice(allocator, payload);
    try dst.appendSlice(allocator, "\r\n");
}

pub const IoUringHttpServer = struct {
    allocator: std.mem.Allocator,
    listen_fd: linux.fd_t,
    bound_port: u16,
    ring: linux.IoUring,
    conns: [MAX_CONNS]ConnState = @splat(.{}),
    engine: *sched.ContinuousBatchEngine,
    tok: ?*const tok_mod.BpeTokenizer,
    accept_armed: bool = false,
    timeout_armed: bool = false,

    pub fn init(
        allocator: std.mem.Allocator,
        bind_ip: [4]u8,
        port: u16,
        engine: *sched.ContinuousBatchEngine,
        tok: ?*const tok_mod.BpeTokenizer,
    ) !IoUringHttpServer {
        const s_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
        if (linux.errno(s_rc) != .SUCCESS) return error.SocketFailed;
        const lfd: linux.fd_t = @intCast(s_rc);
        errdefer _ = linux.close(lfd);

        const one: u32 = 1;
        _ = linux.setsockopt(lfd, linux.SOL.SOCKET, linux.SO.REUSEADDR, std.mem.asBytes(&one), @sizeOf(u32));

        var sa = linux.sockaddr.in{
            .family = linux.AF.INET,
            .port = std.mem.nativeToBig(u16, port),
            .addr = @bitCast(bind_ip),
        };
        const b_rc = linux.bind(lfd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in));
        if (linux.errno(b_rc) != .SUCCESS) return error.BindFailed;

        const l_rc = linux.listen(lfd, 64);
        if (linux.errno(l_rc) != .SUCCESS) return error.ListenFailed;

        var bound_sa = std.mem.zeroes(linux.sockaddr.in);
        var slen: linux.socklen_t = @sizeOf(linux.sockaddr.in);
        const g_rc = linux.getsockname(lfd, @ptrCast(&bound_sa), &slen);
        if (linux.errno(g_rc) != .SUCCESS) return error.GetsocknameFailed;
        const actual_port = std.mem.bigToNative(u16, bound_sa.port);

        const ring = try linux.IoUring.init(256, 0);

        return .{
            .allocator = allocator,
            .listen_fd = lfd,
            .bound_port = actual_port,
            .ring = ring,
            .engine = engine,
            .tok = tok,
        };
    }

    pub fn deinit(self: *IoUringHttpServer) void {
        for (&self.conns) |*c| self.closeConn(c);
        self.ring.deinit();
        _ = linux.close(self.listen_fd);
    }

    fn closeConn(self: *IoUringHttpServer, c: *ConnState) void {
        if (!c.in_use) return;
        _ = linux.close(c.fd);
        if (c.rx_buf.len > 0) self.allocator.free(c.rx_buf);
        c.tx_queue.deinit(self.allocator);
        if (c.model_name.len > 0) self.allocator.free(c.model_name);
        c.stream_text_acc.deinit(self.allocator);
        c.* = .{};
    }

    fn armAccept(self: *IoUringHttpServer) !void {
        if (self.accept_armed) return;
        _ = try self.ring.accept(SOCK_TAG_ACCEPT, self.listen_fd, null, null, linux.SOCK.NONBLOCK | linux.SOCK.CLOEXEC);
        self.accept_armed = true;
    }

    fn armRecv(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.recv_armed or c.rx_len >= c.rx_buf.len) return;
        _ = try self.ring.recv(SOCK_TAG_RECV_BASE + idx, c.fd, .{ .buffer = c.rx_buf[c.rx_len..] }, 0);
        c.recv_armed = true;
    }

    fn armSend(self: *IoUringHttpServer, idx: usize) !void {
        var c = &self.conns[idx];
        if (!c.in_use or c.send_armed) return;
        if (c.tx_off >= c.tx_queue.items.len) {
            c.tx_queue.clearRetainingCapacity();
            c.tx_off = 0;
            if (c.close_after_send) {
                self.closeConn(c);
            }
            return;
        }
        _ = try self.ring.send(SOCK_TAG_SEND_BASE + idx, c.fd, c.tx_queue.items[c.tx_off..], 0);
        c.send_armed = true;
    }

    fn encodePromptTokens(self: *IoUringHttpServer, prompt: []const u8, images: []const mm.DecodedImage) ![]u32 {
        const is_real = self.engine.m.is_real_weights;
        const vocab_mod: u32 = @intCast(decode.VOCAB_SIZE - 8);
        if (self.tok) |t| {
            if (is_real and images.len > 0) {
                const marker = "<|content_image|>";
                var ids = std.ArrayList(u32).empty;
                errdefer ids.deinit(self.allocator);
                var cursor: usize = 0;
                var img_idx: usize = 0;
                while (cursor < prompt.len) {
                    const next_pos = std.mem.indexOfPos(u8, prompt, cursor, marker) orelse prompt.len;
                    if (next_pos > cursor) {
                        const seg_ids = try t.encode(self.allocator, prompt[cursor..next_pos], false);
                        defer self.allocator.free(seg_ids);
                        try ids.appendSlice(self.allocator, seg_ids);
                    }
                    if (next_pos < prompt.len) {
                        const n_cells: usize = if (img_idx < images.len) images[img_idx].cellCount() else 1;
                        img_idx += 1;
                        for (0..n_cells) |_| try ids.append(self.allocator, cfg.image_token_id);
                        cursor = next_pos + marker.len;
                    } else {
                        break;
                    }
                }
                if (ids.items.len > 0) return try ids.toOwnedSlice(self.allocator);
                ids.deinit(self.allocator);
            }
            const raw_ids = try t.encode(self.allocator, prompt, false);
            if (raw_ids.len > 0) {
                if (!is_real) {
                    for (raw_ids) |*id| id.* = (id.* % vocab_mod) + 4;
                }
                return raw_ids;
            }
            self.allocator.free(raw_ids);
        }
        const n = @max(prompt.len, 4);
        const ids = try self.allocator.alloc(u32, n);
        for (0..n) |i| {
            const b: u32 = if (i < prompt.len) prompt[i] else @intCast(i);
            ids[i] = (b % vocab_mod) + 4;
        }
        return ids;
    }

    fn decodeTokenPiece(self: *IoUringHttpServer, c: *ConnState, token_id: u32) ![]u8 {
        if (c.stream_dec) |*sd| {
            return try sd.pushToken(token_id);
        }
        // Synthetic ASCII piece when no tokenizer loaded
        const ch: u8 = @intCast('a' + (token_id % 26));
        return try std.fmt.allocPrint(self.allocator, "{c}", .{ch});
    }

    fn handleCompleteRequest(self: *IoUringHttpServer, idx: usize, parsed: HttpParseResult) !void {
        var c = &self.conns[idx];
        var req = try api.parseApiRequest(self.allocator, parsed.method, parsed.target, parsed.body);
        errdefer req.deinit();

        switch (req.route) {
            .health => {
                const body = try api.formatHealthJson(self.allocator);
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "200 OK", body, parsed.keep_alive);
                defer self.allocator.free(resp);
                try c.tx_queue.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                req.deinit();
                try self.armSend(idx);
            },
            .models => {
                const body = try api.formatModelsJson(self.allocator);
                defer self.allocator.free(body);
                const resp = try formatHttpJsonResponse(self.allocator, "200 OK", body, parsed.keep_alive);
                defer self.allocator.free(resp);
                try c.tx_queue.appendSlice(self.allocator, resp);
                c.close_after_send = !parsed.keep_alive;
                req.deinit();
                try self.armSend(idx);
            },
            .not_found => {
                const resp = try formatHttpJsonResponse(self.allocator, "404 Not Found", "{\"error\":\"not_found\"}\n", false);
                defer self.allocator.free(resp);
                try c.tx_queue.appendSlice(self.allocator, resp);
                c.close_after_send = true;
                req.deinit();
                try self.armSend(idx);
            },
            .completions, .chat_completions, .anthropic_messages => {
                const prompt_ids = try self.encodePromptTokens(req.prompt_text, req.images);
                defer self.allocator.free(prompt_ids);
                const eos_id = if (self.tok) |t| t.eos_id else null;

                // Ownership of `req.images` transfers cleanly to `enqueue`
                const imgs = req.images;
                req.images = &.{};
                const rid = try self.engine.enqueue(prompt_ids, imgs, req.sampling, eos_id);

                c.req_id = rid;
                c.route = req.route;
                c.stream = req.sampling.stream;
                if (c.model_name.len > 0) self.allocator.free(c.model_name);
                c.model_name = req.model_name;
                req.model_name = &.{};
                c.prompt_tokens_n = prompt_ids.len;
                c.stream_text_acc.clearRetainingCapacity();
                c.stream_dec = if (self.tok) |t| tok_mod.BpeTokenizer.StreamDecoder.init(t, self.allocator, true) else null;

                if (c.stream) {
                    const hdr = try formatHttpSseHeader(self.allocator);
                    defer self.allocator.free(hdr);
                    try c.tx_queue.appendSlice(self.allocator, hdr);
                    if (c.route == .anthropic_messages) {
                        const st_ev = try api.formatAnthropicSseStart(self.allocator, rid, c.model_name, c.prompt_tokens_n);
                        defer self.allocator.free(st_ev);
                        try appendHttpChunk(self.allocator, &c.tx_queue, st_ev);
                    }
                    try self.armSend(idx);
                }
                self.allocator.free(req.prompt_text);
            },
        }
    }

    fn dispatchDeltas(self: *IoUringHttpServer) !void {
        const deltas = try self.engine.takeDeltas(self.allocator);
        defer self.allocator.free(deltas);

        for (deltas) |d| {
            var target_idx: ?usize = null;
            for (self.conns, 0..) |c, ci| {
                if (c.in_use and c.req_id == d.req_id) {
                    target_idx = ci;
                    break;
                }
            }
            const ci = target_idx orelse continue;
            var c = &self.conns[ci];
            const piece = try self.decodeTokenPiece(c, d.token_id);
            defer self.allocator.free(piece);

            if (c.stream) {
                switch (c.route) {
                    .completions, .chat_completions => {
                        if (piece.len > 0) {
                            const sse = try api.formatOpenAiSseDelta(self.allocator, c.route == .chat_completions, c.req_id, c.model_name, piece, null);
                            defer self.allocator.free(sse);
                            try appendHttpChunk(self.allocator, &c.tx_queue, sse);
                        }
                        if (d.finished) {
                            if (c.stream_dec) |*sd| {
                                const rem = try sd.flush();
                                defer self.allocator.free(rem);
                                if (rem.len > 0) {
                                    const sse_rem = try api.formatOpenAiSseDelta(self.allocator, c.route == .chat_completions, c.req_id, c.model_name, rem, null);
                                    defer self.allocator.free(sse_rem);
                                    try appendHttpChunk(self.allocator, &c.tx_queue, sse_rem);
                                }
                            }
                            const end_ev = try api.formatOpenAiSseDelta(self.allocator, c.route == .chat_completions, c.req_id, c.model_name, "", d.finish_reason);
                            defer self.allocator.free(end_ev);
                            try appendHttpChunk(self.allocator, &c.tx_queue, end_ev);
                            try appendHttpChunk(self.allocator, &c.tx_queue, "data: [DONE]\n\n");
                            try c.tx_queue.appendSlice(self.allocator, "0\r\n\r\n");
                            c.close_after_send = true;
                            c.req_id = 0;
                        }
                    },
                    .anthropic_messages => {
                        if (piece.len > 0) {
                            const sse = try api.formatAnthropicSseDelta(self.allocator, piece);
                            defer self.allocator.free(sse);
                            try appendHttpChunk(self.allocator, &c.tx_queue, sse);
                        }
                        if (d.finished) {
                            const stop_ev = try api.formatAnthropicSseStop(self.allocator, d.completion_tokens, if (std.mem.eql(u8, d.finish_reason, "stop")) "end_turn" else "max_tokens");
                            defer self.allocator.free(stop_ev);
                            try appendHttpChunk(self.allocator, &c.tx_queue, stop_ev);
                            try c.tx_queue.appendSlice(self.allocator, "0\r\n\r\n");
                            c.close_after_send = true;
                            c.req_id = 0;
                        }
                    },
                    else => {},
                }
                try self.armSend(ci);
            } else {
                try c.stream_text_acc.appendSlice(self.allocator, piece);
                if (d.finished) {
                    if (c.stream_dec) |*sd| {
                        const rem = try sd.flush();
                        defer self.allocator.free(rem);
                        try c.stream_text_acc.appendSlice(self.allocator, rem);
                    }
                    const json_body = switch (c.route) {
                        .completions => try api.formatCompletionJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.finish_reason),
                        .chat_completions => try api.formatChatCompletionJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, d.finish_reason),
                        .anthropic_messages => try api.formatAnthropicMessageJson(self.allocator, c.req_id, c.model_name, c.stream_text_acc.items, d.prompt_tokens, d.completion_tokens, if (std.mem.eql(u8, d.finish_reason, "stop")) "end_turn" else "max_tokens"),
                        else => return,
                    };
                    defer self.allocator.free(json_body);
                    const http_resp = try formatHttpJsonResponse(self.allocator, "200 OK", json_body, true);
                    defer self.allocator.free(http_resp);
                    try c.tx_queue.appendSlice(self.allocator, http_resp);
                    c.req_id = 0;
                    try self.armSend(ci);
                }
            }
        }
    }

    pub fn run(self: *IoUringHttpServer, stop_flag: *std.atomic.Value(bool)) !void {
        try self.armAccept();
        var cqes: [64]linux.io_uring_cqe = undefined;
        var idle_ts = linux.kernel_timespec{ .sec = 0, .nsec = 5_000_000 }; // 5 ms wakeup when idle

        while (!stop_flag.load(.acquire)) {
            if (!self.engine.hasActiveWork() and !self.timeout_armed) {
                _ = try self.ring.timeout(SOCK_TAG_TIMEOUT, &idle_ts, 0, 0);
                self.timeout_armed = true;
            }
            _ = try self.ring.submit();

            const wait_n: u32 = if (self.engine.hasActiveWork()) 0 else 1;
            const n_cqe = try self.ring.copy_cqes(&cqes, wait_n);

            for (cqes[0..n_cqe]) |cqe| {
                const tag = cqe.user_data;
                if (tag == SOCK_TAG_TIMEOUT) {
                    self.timeout_armed = false;
                    continue;
                } else if (tag == SOCK_TAG_ACCEPT) {
                    self.accept_armed = false;
                    if (cqe.res >= 0) {
                        const cfd: linux.fd_t = @intCast(cqe.res);
                        const one: u32 = 1;
                        _ = linux.setsockopt(cfd, linux.IPPROTO.TCP, linux.TCP.NODELAY, std.mem.asBytes(&one), @sizeOf(u32));

                        var slot_opt: ?usize = null;
                        for (self.conns, 0..) |c, ci| {
                            if (!c.in_use) {
                                slot_opt = ci;
                                break;
                            }
                        }
                        if (slot_opt) |ci| {
                            self.conns[ci] = .{
                                .in_use = true,
                                .fd = cfd,
                                .rx_buf = try self.allocator.alloc(u8, RX_BUF_CAP),
                            };
                            try self.armRecv(ci);
                        } else {
                            _ = linux.close(cfd);
                        }
                    }
                    try self.armAccept();
                } else if (tag >= SOCK_TAG_RECV_BASE and tag < SOCK_TAG_SEND_BASE) {
                    const ci: usize = @intCast(tag - SOCK_TAG_RECV_BASE);
                    var c = &self.conns[ci];
                    if (!c.in_use) continue;
                    c.recv_armed = false;
                    if (cqe.res <= 0) {
                        self.closeConn(c);
                        continue;
                    }
                    c.rx_len += @intCast(cqe.res);

                    while (c.in_use and c.rx_len > 0) {
                        const pr = try parseHttpRequest(c.rx_buf[0..c.rx_len]);
                        if (!pr.complete) break;
                        try self.handleCompleteRequest(ci, pr);
                        if (pr.total_consumed < c.rx_len) {
                            const rem = c.rx_len - pr.total_consumed;
                            std.mem.copyForwards(u8, c.rx_buf[0..rem], c.rx_buf[pr.total_consumed..c.rx_len]);
                            c.rx_len = rem;
                        } else {
                            c.rx_len = 0;
                        }
                    }
                    if (c.in_use and !c.close_after_send and c.req_id == 0) {
                        try self.armRecv(ci);
                    }
                } else if (tag >= SOCK_TAG_SEND_BASE) {
                    const ci: usize = @intCast(tag - SOCK_TAG_SEND_BASE);
                    var c = &self.conns[ci];
                    if (!c.in_use) continue;
                    c.send_armed = false;
                    if (cqe.res <= 0) {
                        self.closeConn(c);
                        continue;
                    }
                    c.tx_off += @intCast(cqe.res);
                    try self.armSend(ci);
                }
            }

            if (try self.engine.step()) {
                try self.dispatchDeltas();
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Live Loopback E2E Server Test Harness (--test-server)
// ---------------------------------------------------------------------------

const ClientTestCtx = struct {
    port: u16,
    stop_flag: *std.atomic.Value(bool),
    err_flag: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    passed_checks: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn tcpExchange(allocator: std.mem.Allocator, port: u16, req_bytes: []const u8, expect_substr: []const u8) ![]u8 {
    const s_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, linux.IPPROTO.TCP);
    if (linux.errno(s_rc) != .SUCCESS) return error.SocketFailed;
    const fd: linux.fd_t = @intCast(s_rc);
    defer _ = linux.close(fd);

    const sa = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;

    var woff: usize = 0;
    while (woff < req_bytes.len) {
        const wrc = linux.write(fd, req_bytes[woff..].ptr, req_bytes.len - woff);
        if (linux.errno(wrc) != .SUCCESS) return error.WriteFailed;
        woff += wrc;
    }

    var resp = std.ArrayList(u8).empty;
    errdefer resp.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    var tries: usize = 0;
    while (tries < 2000) : (tries += 1) {
        const rrc = linux.read(fd, &tmp, tmp.len);
        const er = linux.errno(rrc);
        if (er != .SUCCESS) return error.ReadFailed;
        if (rrc == 0) break;
        try resp.appendSlice(allocator, tmp[0..rrc]);
        if (std.mem.indexOf(u8, resp.items, expect_substr) != null) {
            if (std.mem.indexOf(u8, req_bytes, "/health") != null or std.mem.indexOf(u8, req_bytes, "/v1/models") != null or std.mem.indexOf(u8, resp.items, "\n\r\n") != null or std.mem.indexOf(u8, resp.items, "}\n") != null) {
                if (std.mem.indexOf(u8, req_bytes, "\"stream\":true") == null or std.mem.indexOf(u8, resp.items, "0\r\n\r\n") != null) {
                    break;
                }
            }
        }
    }
    if (std.mem.indexOf(u8, resp.items, expect_substr) == null) return error.AssertionFailed;
    return try resp.toOwnedSlice(allocator);
}

fn clientTestThreadFn(ctx: *ClientTestCtx) void {
    defer ctx.stop_flag.store(true, .release);
    const alloc = std.heap.page_allocator;

    // 1. GET /health & GET /v1/models
    const r1 = tcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
        ctx.err_flag.store(1, .release);
        return;
    };
    alloc.free(r1);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    const r2 = tcpExchange(alloc, ctx.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "inkling-2-mini") catch {
        ctx.err_flag.store(2, .release);
        return;
    };
    alloc.free(r2);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 2. POST /v1/completions (non-streaming)
    const c_body = "{\"model\":\"inkling-2-mini\",\"prompt\":\"Hello HIX2\",\"max_tokens\":4,\"temperature\":0,\"stream\":false}";
    const c_req = std.fmt.allocPrint(alloc, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ c_body.len, c_body }) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(c_req);
    const r3 = tcpExchange(alloc, ctx.port, c_req, "\"object\":\"text_completion\"") catch {
        ctx.err_flag.store(4, .release);
        return;
    };
    alloc.free(r3);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 3. POST /v1/chat/completions (streaming SSE + multimodal base64 PPM image -> Queue 1 ViT!)
    const ppm_raw = "P6\n1 1\n255\n\x40\x80\xC0";
    var b64_buf: [64]u8 = undefined;
    const b64 = std.base64.standard.Encoder.encode(&b64_buf, ppm_raw);
    const mm_body = std.fmt.allocPrint(alloc, "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"See \"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}}]}}]}}", .{b64}) catch {
        ctx.err_flag.store(5, .release);
        return;
    };
    defer alloc.free(mm_body);
    const mm_req = std.fmt.allocPrint(alloc, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ mm_body.len, mm_body }) catch {
        ctx.err_flag.store(6, .release);
        return;
    };
    defer alloc.free(mm_req);
    const r4 = tcpExchange(alloc, ctx.port, mm_req, "data: [DONE]") catch {
        ctx.err_flag.store(7, .release);
        return;
    };
    alloc.free(r4);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);

    // 4. POST /v1/messages (Anthropic SSE stream)
    const a_body = "{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":4,\"system\":\"Be brief\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    const a_req = std.fmt.allocPrint(alloc, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ a_body.len, a_body }) catch {
        ctx.err_flag.store(8, .release);
        return;
    };
    defer alloc.free(a_req);
    const r5 = tcpExchange(alloc, ctx.port, a_req, "event: message_stop") catch {
        ctx.err_flag.store(9, .release);
        return;
    };
    alloc.free(r5);
    _ = ctx.passed_checks.fetchAdd(1, .acq_rel);
}

pub fn runServerLoopbackSelfTest(
    allocator: std.mem.Allocator,
    engine: *sched.ContinuousBatchEngine,
    tok: ?*const tok_mod.BpeTokenizer,
    out: anytype,
) !void {
    const free_before = engine.m.pager.freeBlocksRemaining(5);
    var srv = try IoUringHttpServer.init(allocator, .{ 127, 0, 0, 1 }, 0, engine, tok);
    defer srv.deinit();

    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = ClientTestCtx{
        .port = srv.bound_port,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, clientTestThreadFn, .{&ctx});
    try srv.run(&stop_flag);
    thr.join();

    const err_code = ctx.err_flag.load(.acquire);
    const checks = ctx.passed_checks.load(.acquire);
    if (err_code != 0 or checks != 5) {
        try out.print("FAIL io_uring_server loopback: err={d} checks={d}/5\n", .{ err_code, checks });
        return error.VerificationFailed;
    }
    engine.clearRadixCache();
    const free_after = engine.m.pager.freeBlocksRemaining(5);
    if (free_before != free_after) return error.VerificationFailed;
    if (engine.tp) |*tp| {
        for (1..tp.world) |r| {
            if (tp.models[r].pager.freeBlocksRemaining(5) != free_before) return error.VerificationFailed;
        }
    }

    try out.print(
        "[PASS] io_uring_server_e2e (port={d} checks=5/5 health+models+completions+chat_multimodal_sse+anthropic_sse): vision_calls={d} kv_leaks=0\n",
        .{ srv.bound_port, engine.total_vision_calls },
    );
}

test "HTTP/1.1 parser handles partial & complete Content-Length frames" {
    const partial = try parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nabc");
    try std.testing.expect(!partial.complete);

    const full = try parseHttpRequest("POST /v1/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhelloextra");
    try std.testing.expect(full.complete);
    try std.testing.expectEqualStrings("POST", full.method);
    try std.testing.expectEqualStrings("/v1/completions", full.target);
    try std.testing.expectEqualStrings("hello", full.body);
}
