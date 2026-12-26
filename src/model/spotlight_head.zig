//! Shared Spotlight sidecar head (`spotlight_head.safetensors`) for any causal
//! hybrid/full-attention architecture (e.g., LFM3 `[6, 16]`, Qwen4 `[10, 16]`).
//!
//! Computes:
//!   - Learned per-(global layer, head) softmax temperatures `head_temps` (`inv_temp = 1 / temp`)
//!   - Per-(global layer, head) linear weights `head_weights`
//!   - Optional compact 2-layer SiLU MLP over pooled `[mean, max, sum, log1p(100*sum)]` item features
//!   - Temperature-calibrated probabilities in `[0.0, 1.0]` via `sigmoid(logit_scale * lin + logit_bias + mlp(x))`
const std = @import("std");
const util = @import("util");
const st = @import("../loader/safetensors.zig");
const spotlight_types = @import("spotlight_types.zig");

/// Hard cap on `.host_pinned` raw JSON `per_head: true` buffer bytes per rank (16 MiB).
/// Calibrated `SpotlightHead` sidecar scoring inherits the engine's `max_seq_len` instead.
pub const MAX_SPOTLIGHT_PER_HEAD_BYTES: usize = 16 * 1024 * 1024;

pub fn SpotlightHeadWithDefaultShape(comptime default_layers: ?usize, comptime default_heads: ?usize) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        n_global_layers: u32 = if (default_layers) |dl| @intCast(dl) else 0,
        n_q_heads: u32 = if (default_heads) |dh| @intCast(dh) else 0,
        /// `[n_global_layers * n_q_heads]`
        head_weights: []f32,
        /// `[n_global_layers * n_q_heads]` (1.0 / tau)
        head_inv_temps: []f32,
        has_nonunit_temps: bool = false,
        logit_scale: f32 = 1.0,
        logit_bias: f32 = 0.0,
        /// Optional 2-layer MLP (`in_dim` is 1*H, 2*H, or 4*H where H = n_global_layers * n_q_heads).
        mlp_in_dim: usize = 0,
        mlp_hidden: usize = 0,
        mlp_w1: []f32 = &.{}, // [mlp_hidden, mlp_in_dim]
        mlp_b1: []f32 = &.{}, // [mlp_hidden]
        mlp_w2: []f32 = &.{}, // [mlp_hidden]
        mlp_b2: f32 = 0.0,

        pub fn deinit(self: *Self) void {
            self.allocator.free(self.head_weights);
            self.allocator.free(self.head_inv_temps);
            if (self.mlp_w1.len > 0) self.allocator.free(self.mlp_w1);
            if (self.mlp_b1.len > 0) self.allocator.free(self.mlp_b1);
            if (self.mlp_w2.len > 0) self.allocator.free(self.mlp_w2);
            self.* = undefined;
        }

        pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Self {
            if (comptime default_layers == null or default_heads == null) {
                @compileError("SpotlightHead.loadFromFile requires a default shape; call loadFromFileForShape");
            }
            return try loadFromFileForShape(allocator, io, path, default_layers.?, default_heads.?);
        }

        pub fn loadFromSlice(allocator: std.mem.Allocator, data: []const u8) !Self {
            if (comptime default_layers == null or default_heads == null) {
                @compileError("SpotlightHead.loadFromSlice requires a default shape; call loadFromSliceForShape");
            }
            return try loadFromSliceForShape(allocator, data, default_layers.?, default_heads.?);
        }

        pub fn loadFromSafetensors(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile) !Self {
            if (comptime default_layers == null or default_heads == null) {
                @compileError("SpotlightHead.loadFromSafetensors requires a default shape; call loadFromSafetensorsForShape");
            }
            return try loadFromSafetensorsForShape(allocator, sf, default_layers.?, default_heads.?);
        }

        pub fn loadFromFileForShape(
            allocator: std.mem.Allocator,
            io: std.Io,
            path: []const u8,
            expected_layers: usize,
            expected_heads: usize,
        ) !Self {
            const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
                error.IsDir => blk: {
                    const trimmed = std.mem.trimEnd(u8, path, "/");
                    const inner = try std.fmt.allocPrint(allocator, "{s}/spotlight_head.safetensors", .{trimmed});
                    defer allocator.free(inner);
                    break :blk try std.Io.Dir.cwd().readFileAlloc(io, inner, allocator, .limited(64 * 1024 * 1024));
                },
                else => return err,
            };
            defer allocator.free(raw);
            return try loadFromSliceForShape(allocator, raw, expected_layers, expected_heads);
        }

        pub fn loadFromSliceForShape(
            allocator: std.mem.Allocator,
            data: []const u8,
            expected_layers: usize,
            expected_heads: usize,
        ) !Self {
            var sf = try st.SafetensorsFile.fromSlice(allocator, data);
            defer sf.deinit();
            return try loadFromSafetensorsForShape(allocator, &sf, expected_layers, expected_heads);
        }

        pub fn loadFromSafetensorsForShape(
            allocator: std.mem.Allocator,
            sf: *const st.SafetensorsFile,
            expected_layers: usize,
            expected_heads: usize,
        ) !Self {
            if (expected_layers == 0 or expected_heads == 0 or
                expected_layers > std.math.maxInt(u32) or expected_heads > std.math.maxInt(u32))
            {
                return error.InvalidSpotlightHeadShape;
            }
            const n_total = std.math.mul(usize, expected_layers, expected_heads) catch {
                return error.InvalidSpotlightHeadShape;
            };

            const hw_meta = sf.getTensor("head_weights") orelse return error.InvalidSpotlightHead;
            if (hw_meta.ndim != 2) return error.InvalidSpotlightHead;
            const hw_shape = hw_meta.shapeSlice();
            if (hw_shape[0] != expected_layers or hw_shape[1] != expected_heads) {
                return error.InvalidSpotlightHeadShape;
            }
            const head_weights = try readTensorAsF32(allocator, sf, hw_meta);
            errdefer allocator.free(head_weights);

            const head_inv_temps = try allocator.alloc(f32, n_total);
            errdefer allocator.free(head_inv_temps);
            var has_nonunit_temps = false;
            if (sf.getTensor("head_temps")) |ht_meta| {
                if (ht_meta.ndim != 2 or ht_meta.shapeSlice()[0] != expected_layers or ht_meta.shapeSlice()[1] != expected_heads) {
                    return error.InvalidSpotlightHeadShape;
                }
                const temps = try readTensorAsF32(allocator, sf, ht_meta);
                defer allocator.free(temps);
                for (temps, 0..) |t, i| {
                    const safe_t = if (std.math.isFinite(t) and t > 1.0e-4) t else 1.0;
                    const inv_t = 1.0 / safe_t;
                    head_inv_temps[i] = inv_t;
                    if (@abs(inv_t - 1.0) > 1.0e-5) has_nonunit_temps = true;
                }
            } else {
                @memset(head_inv_temps, 1.0);
            }

            var logit_scale: f32 = 1.0;
            if (sf.getTensor("logit_scale")) |ls_meta| {
                if (ls_meta.numel() != 1) return error.InvalidSpotlightHeadShape;
                const v = try readTensorAsF32(allocator, sf, ls_meta);
                defer allocator.free(v);
                logit_scale = v[0];
            }

            var logit_bias: f32 = 0.0;
            if (sf.getTensor("logit_bias")) |lb_meta| {
                if (lb_meta.numel() != 1) return error.InvalidSpotlightHeadShape;
                const v = try readTensorAsF32(allocator, sf, lb_meta);
                defer allocator.free(v);
                logit_bias = v[0];
            }

            var mlp_in_dim: usize = 0;
            var mlp_hidden: usize = 0;
            var mlp_w1: []f32 = &.{};
            var mlp_b1: []f32 = &.{};
            var mlp_w2: []f32 = &.{};
            var mlp_b2: f32 = 0.0;
            errdefer {
                if (mlp_w1.len > 0) allocator.free(mlp_w1);
                if (mlp_b1.len > 0) allocator.free(mlp_b1);
                if (mlp_w2.len > 0) allocator.free(mlp_w2);
            }

            if (sf.getTensor("mlp_w1")) |w1_meta| {
                if (w1_meta.ndim != 2) return error.InvalidSpotlightHeadShape;
                const s1 = w1_meta.shapeSlice();
                mlp_hidden = s1[0];
                mlp_in_dim = s1[1];
                if (mlp_hidden == 0 or (mlp_in_dim != n_total and mlp_in_dim != 2 * n_total and mlp_in_dim != 4 * n_total)) {
                    return error.InvalidSpotlightHeadShape;
                }
                const b1_meta = sf.getTensor("mlp_b1") orelse return error.InvalidSpotlightHead;
                const w2_meta = sf.getTensor("mlp_w2") orelse return error.InvalidSpotlightHead;
                const b2_meta = sf.getTensor("mlp_b2") orelse return error.InvalidSpotlightHead;

                if (b1_meta.numel() != mlp_hidden or w2_meta.numel() != mlp_hidden or b2_meta.numel() != 1) {
                    return error.InvalidSpotlightHeadShape;
                }
                if (w2_meta.ndim == 2 and (w2_meta.shapeSlice()[0] != 1 or w2_meta.shapeSlice()[1] != mlp_hidden)) {
                    return error.InvalidSpotlightHeadShape;
                }
                mlp_w1 = try readTensorAsF32(allocator, sf, w1_meta);
                mlp_b1 = try readTensorAsF32(allocator, sf, b1_meta);
                mlp_w2 = try readTensorAsF32(allocator, sf, w2_meta);
                const b2v = try readTensorAsF32(allocator, sf, b2_meta);
                defer allocator.free(b2v);
                mlp_b2 = b2v[0];
            }

            return .{
                .allocator = allocator,
                .n_global_layers = @intCast(expected_layers),
                .n_q_heads = @intCast(expected_heads),
                .head_weights = head_weights,
                .head_inv_temps = head_inv_temps,
                .has_nonunit_temps = has_nonunit_temps,
                .logit_scale = logit_scale,
                .logit_bias = logit_bias,
                .mlp_in_dim = mlp_in_dim,
                .mlp_hidden = mlp_hidden,
                .mlp_w1 = mlp_w1,
                .mlp_b1 = mlp_b1,
                .mlp_w2 = mlp_w2,
                .mlp_b2 = mlp_b2,
            };
        }

        pub fn layerInvTemps(self: *const Self, global_layer_idx: usize) []const f32 {
            const off = global_layer_idx * self.n_q_heads;
            return self.head_inv_temps[off .. off + self.n_q_heads];
        }

        pub fn maxPerHeadCtxTokens(self: *const Self) usize {
            const n_heads: usize = @as(usize, self.n_global_layers) * self.n_q_heads;
            if (n_heads == 0) return 0;
            const by_bytes = MAX_SPOTLIGHT_PER_HEAD_BYTES / (n_heads * @sizeOf(f32));
            return @min(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS, by_bytes);
        }

        /// Computes weighted per-token scores (`out_token_scores`, len `ctx_len`) and, when
        /// `num_lines > 0` and `line_entries.len == ctx_len`, calibrated per-line probabilities
        /// in `[0.0, 1.0]` (`out_line_scores`, len `num_lines`).
        pub fn scoreTokensAndLines(
            self: *const Self,
            allocator: std.mem.Allocator,
            per_head_scores: []const f32, // [n_global_layers * n_q_heads * ctx_len]
            ctx_len: usize,
            num_lines: usize,
            line_entries: []const spotlight_types.SpotlightTokenLineEntry,
            line_weights: []const spotlight_types.SpotlightTokenLineWeight,
        ) !struct { token_scores: []f32, line_scores: []f32 } {
            const n_heads: usize = @as(usize, self.n_global_layers) * self.n_q_heads;
            const expected_elems = std.math.mul(usize, n_heads, ctx_len) catch return error.InvalidSpotlightRequest;
            if (per_head_scores.len != expected_elems) return error.InvalidSpotlightHead;

            const token_scores = try allocator.alloc(f32, ctx_len);
            errdefer allocator.free(token_scores);
            @memset(token_scores, 0.0);

            var abs_w_sum: f32 = 0.0;
            for (self.head_weights) |w| abs_w_sum += @abs(w);
            const inv_norm: f32 = if (abs_w_sum > 1.0e-8) (1.0 / abs_w_sum) else (1.0 / @as(f32, @floatFromInt(n_heads)));

            for (0..n_heads) |hi| {
                const w = self.head_weights[hi] * inv_norm;
                if (w == 0.0) continue;
                const row = per_head_scores[hi * ctx_len ..][0..ctx_len];
                for (0..ctx_len) |ti| {
                    token_scores[ti] += row[ti] * w;
                }
            }

            if (num_lines == 0 or line_entries.len != ctx_len) {
                return .{ .token_scores = token_scores, .line_scores = &.{} };
            }

            const line_scores = try allocator.alloc(f32, num_lines);
            errdefer allocator.free(line_scores);

            // Pool per-(line, head) stats across context tokens in one pass.
            const line_head_elems = std.math.mul(usize, num_lines, n_heads) catch return error.InvalidSpotlightRequest;
            const line_sum = try allocator.alloc(f32, line_head_elems);
            defer allocator.free(line_sum);
            @memset(line_sum, 0.0);

            const line_max = try allocator.alloc(f32, line_head_elems);
            defer allocator.free(line_max);
            @memset(line_max, 0.0);

            const line_w = try allocator.alloc(f32, num_lines);
            defer allocator.free(line_w);
            @memset(line_w, 0.0);

            for (line_entries, 0..) |entry, ti| {
                const wslice = line_weights[entry.offset .. entry.offset + entry.len];
                for (wslice) |tw| {
                    const li: usize = tw.line_idx;
                    if (li >= num_lines) continue;
                    line_w[li] += tw.weight;
                    const dst_base = li * n_heads;
                    for (0..n_heads) |hi| {
                        const s = per_head_scores[hi * ctx_len + ti];
                        if (!std.math.isFinite(s)) continue;
                        line_sum[dst_base + hi] += s * tw.weight;
                        if (s > line_max[dst_base + hi]) line_max[dst_base + hi] = s;
                    }
                }
            }

            const use_mlp = (self.mlp_hidden > 0 and self.mlp_in_dim > 0);
            const feat_buf: []f32 = if (use_mlp) try allocator.alloc(f32, self.mlp_in_dim) else &.{};
            defer if (use_mlp) allocator.free(feat_buf);

            for (0..num_lines) |li| {
                const base = li * n_heads;
                const w_tot = line_w[li];
                const inv_wt: f32 = if (w_tot > 1.0e-6) (1.0 / w_tot) else 0.0;

                var lin: f32 = 0.0;
                for (0..n_heads) |hi| {
                    lin += self.head_weights[hi] * line_sum[base + hi];
                }
                var logit: f32 = self.logit_scale * lin + self.logit_bias;

                if (use_mlp) {
                    if (self.mlp_in_dim == n_heads) {
                        for (0..n_heads) |hi| feat_buf[hi] = line_sum[base + hi];
                    } else if (self.mlp_in_dim == 2 * n_heads) {
                        for (0..n_heads) |hi| {
                            feat_buf[hi] = line_sum[base + hi] * inv_wt;
                            feat_buf[n_heads + hi] = line_max[base + hi];
                        }
                    } else {
                        for (0..n_heads) |hi| {
                            const s = line_sum[base + hi];
                            feat_buf[hi] = s * inv_wt;
                            feat_buf[n_heads + hi] = line_max[base + hi];
                            feat_buf[2 * n_heads + hi] = s;
                            feat_buf[3 * n_heads + hi] = @log(1.0 + 100.0 * @max(@as(f32, 0.0), s));
                        }
                    }

                    var mlp_out: f32 = self.mlp_b2;
                    for (0..self.mlp_hidden) |hid| {
                        const row = self.mlp_w1[hid * self.mlp_in_dim ..][0..self.mlp_in_dim];
                        var acc: f32 = self.mlp_b1[hid];
                        for (0..self.mlp_in_dim) |fi| {
                            acc += row[fi] * feat_buf[fi];
                        }
                        // SiLU: x * sigmoid(x)
                        const sig_x = sigmoidF32(acc);
                        mlp_out += self.mlp_w2[hid] * (acc * sig_x);
                    }
                    logit += mlp_out;
                }

                line_scores[li] = sigmoidF32(logit);
            }

            return .{ .token_scores = token_scores, .line_scores = line_scores };
        }

        /// Calibrates linear-only (`mlp_hidden == 0`) weighted GPU token scores into `[0.0, 1.0]`
        /// per-line probabilities cleanly without allocating per-head scratch.
        pub fn calibrateWeightedLines(
            self: *const Self,
            allocator: std.mem.Allocator,
            weighted_token_scores: []const f32,
            num_lines: usize,
            line_entries: []const spotlight_types.SpotlightTokenLineEntry,
            line_weights: []const spotlight_types.SpotlightTokenLineWeight,
        ) ![]f32 {
            if (self.mlp_hidden > 0) return error.InvalidSpotlightRequest;
            if (num_lines == 0 or line_entries.len != weighted_token_scores.len) {
                return error.InvalidSpotlightRequest;
            }
            const line_sum = try allocator.alloc(f32, num_lines);
            defer allocator.free(line_sum);
            @memset(line_sum, 0.0);

            for (line_entries, 0..) |entry, ti| {
                const s = weighted_token_scores[ti];
                if (!std.math.isFinite(s)) continue;
                const wslice = line_weights[entry.offset .. entry.offset + entry.len];
                for (wslice) |tw| {
                    if (tw.line_idx < num_lines) {
                        line_sum[tw.line_idx] += s * tw.weight;
                    }
                }
            }

            const line_scores = try allocator.alloc(f32, num_lines);
            for (0..num_lines) |li| {
                line_scores[li] = sigmoidF32(self.logit_scale * line_sum[li] + self.logit_bias);
            }
            return line_scores;
        }

        /// Validates calibrated sidecar scoring strictly against the served model's `max_seq_len`
        /// (plus `usize` / `u64` multiplication overflow safety on the transient `.host_pinned` buffer).
        pub fn validateContextLimitForMaxSeq(
            self: *const Self,
            ctx_len: usize,
            num_lines: usize,
            max_seq_len: usize,
        ) !void {
            if (ctx_len > max_seq_len) return error.InvalidSpotlightRequest;
            if (self.mlp_hidden > 0 or num_lines == 0) {
                const n_heads: usize = @as(usize, self.n_global_layers) * self.n_q_heads;
                const elems = std.math.mul(usize, n_heads, ctx_len) catch return error.InvalidSpotlightRequest;
                _ = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
                const elems_u64 = std.math.mul(u64, @intCast(n_heads), @intCast(ctx_len)) catch return error.InvalidSpotlightRequest;
                _ = std.math.mul(u64, elems_u64, @sizeOf(f32)) catch return error.InvalidSpotlightRequest;
            }
        }

        pub fn validateContextLimit(
            self: *const Self,
            ctx_len: usize,
            num_lines: usize,
        ) !void {
            if (ctx_len > self.maxPerHeadCtxTokens() and (self.mlp_hidden > 0 or num_lines == 0)) {
                return error.InvalidSpotlightRequest;
            }
        }
    };
}

pub const SpotlightHead = SpotlightHeadWithDefaultShape(null, null);

fn readTensorAsF32(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]f32 {
    const n = tm.numel();
    const raw = sf.tensorBytes(tm);
    if (raw.len != n * tm.dtype.byteSize()) return error.InvalidSpotlightHead;
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (tm.dtype) {
        .f32 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        .f16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                out[i] = util.common.bf16BitsToF32(bits);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn sigmoidF32(x: f32) f32 {
    if (x >= 40.0) return 1.0;
    if (x <= -40.0) return 0.0;
    return 1.0 / (1.0 + @exp(-x));
}

/// Formats the sibling candidate path `<dirname>/spotlight_head.safetensors` (using `.` when
/// `pack_or_dir_path` is a bare filename such as `model.hix2pack`).
pub fn formatSiblingSpotlightHeadPath(allocator: std.mem.Allocator, pack_or_dir_path: []const u8) ![]u8 {
    const trimmed = std.mem.trimEnd(u8, pack_or_dir_path, "/");
    const dir = std.fs.path.dirname(trimmed) orelse ".";
    return std.fmt.allocPrint(allocator, "{s}/spotlight_head.safetensors", .{dir});
}

/// Auto-detects `spotlight_head.safetensors` next to `model_dir` or `pack_path` if present.
pub fn autoDetectSpotlightHeadPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack_or_dir_path: []const u8,
) !?[]u8 {
    const trimmed = std.mem.trimEnd(u8, pack_or_dir_path, "/");
    if (trimmed.len > 0) {
        // 1. If `pack_or_dir_path` is a directory, check `<dir>/spotlight_head.safetensors`.
        const direct = try std.fmt.allocPrint(allocator, "{s}/spotlight_head.safetensors", .{trimmed});
        if (std.Io.Dir.cwd().access(io, direct, .{})) |_| {
            return direct;
        } else |_| {
            allocator.free(direct);
        }
    }
    // 2. If `pack_or_dir_path` is a file (including a bare filename in cwd), check `<dirname>/spotlight_head.safetensors`.
    const sibling = try formatSiblingSpotlightHeadPath(allocator, pack_or_dir_path);
    if (std.Io.Dir.cwd().access(io, sibling, .{})) |_| {
        return sibling;
    } else |_| {
        allocator.free(sibling);
    }
    return null;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

pub fn appendTestSafetensors(
    allocator: std.mem.Allocator,
    entries: []const struct { name: []const u8, shape: []const usize, vals: []const f32 },
) ![]u8 {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');

    var offset: usize = 0;
    for (entries, 0..) |e, i| {
        if (i > 0) try hdr.append(allocator, ',');
        const nbytes = e.vals.len * 4;
        var sbuf = std.ArrayList(u8).empty;
        defer sbuf.deinit(allocator);
        try sbuf.append(allocator, '[');
        for (e.shape, 0..) |d, di| {
            if (di > 0) try sbuf.append(allocator, ',');
            try sbuf.print(allocator, "{d}", .{d});
        }
        try sbuf.append(allocator, ']');
        try hdr.print(allocator, "\"{s}\":{{\"dtype\":\"F32\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{
            e.name,
            sbuf.items,
            offset,
            offset + nbytes,
        });
        offset += nbytes;
    }
    try hdr.append(allocator, '}');

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var len_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_b, hdr.items.len, .little);
    try out.appendSlice(allocator, &len_b);
    try out.appendSlice(allocator, hdr.items);
    for (entries) |e| {
        for (e.vals) |v| {
            var vb: [4]u8 = undefined;
            std.mem.writeInt(u32, &vb, @bitCast(v), .little);
            try out.appendSlice(allocator, &vb);
        }
    }
    return try out.toOwnedSlice(allocator);
}

test "SpotlightHead loads arbitrary (10, 16) Qwen4 shape, rejects mismatches, and bounds per-head ctx" {
    const a = std.testing.allocator;
    const n_layers: usize = 10;
    const n_q_heads: usize = 16;
    const n_heads: usize = n_layers * n_q_heads; // 160
    const mlp_in = 4 * n_heads; // 640
    const mlp_hid = 2;

    var hw: [n_heads]f32 = @splat(0.0);
    hw[0] = 6.0;
    hw[159] = 2.0;

    var ht: [n_heads]f32 = @splat(1.0);
    ht[0] = 0.5; // inv_temp = 2.0

    var w1: [mlp_hid * mlp_in]f32 = @splat(0.0);
    w1[0 * mlp_in + (n_heads + 0)] = 4.0;
    const b1 = [_]f32{ 0.0, -1.0 };
    const w2 = [_]f32{ 2.0, 0.0 };
    const b2 = [_]f32{0.0};
    const lscale = [_]f32{1.0};
    const lbias = [_]f32{-2.5};

    const st_bytes = try appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ n_layers, n_q_heads }, .vals = &hw },
        .{ .name = "head_temps", .shape = &.{ n_layers, n_q_heads }, .vals = &ht },
        .{ .name = "logit_scale", .shape = &.{1}, .vals = &lscale },
        .{ .name = "logit_bias", .shape = &.{1}, .vals = &lbias },
        .{ .name = "mlp_w1", .shape = &.{ mlp_hid, mlp_in }, .vals = &w1 },
        .{ .name = "mlp_b1", .shape = &.{mlp_hid}, .vals = &b1 },
        .{ .name = "mlp_w2", .shape = &.{ 1, mlp_hid }, .vals = &w2 },
        .{ .name = "mlp_b2", .shape = &.{1}, .vals = &b2 },
    });
    defer a.free(st_bytes);

    try std.testing.expectError(error.InvalidSpotlightHeadShape, SpotlightHead.loadFromSliceForShape(a, st_bytes, 6, 16));
    try std.testing.expectError(error.InvalidSpotlightHeadShape, SpotlightHead.loadFromSliceForShape(a, st_bytes, 0, 16));

    var sh = try SpotlightHead.loadFromSliceForShape(a, st_bytes, n_layers, n_q_heads);
    defer sh.deinit();

    try std.testing.expectEqual(@as(u32, 10), sh.n_global_layers);
    try std.testing.expectEqual(@as(u32, 16), sh.n_q_heads);
    try std.testing.expect(sh.has_nonunit_temps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), sh.layerInvTemps(0)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sh.layerInvTemps(9)[15], 1e-6);
    try std.testing.expectEqual(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS, sh.maxPerHeadCtxTokens());

    // Calibrated sidecar inherits model max_seq_len (262K, 512K, 1M) without a hardcoded 262K cap.
    try sh.validateContextLimitForMaxSeq(262_144, 2, 262_144);
    try sh.validateContextLimitForMaxSeq(524_288, 2, 1_048_576);
    try sh.validateContextLimitForMaxSeq(1_048_576, 2, 1_048_576);
    try std.testing.expectError(error.InvalidSpotlightRequest, sh.validateContextLimitForMaxSeq(262_145, 2, 262_144));
    try std.testing.expectError(error.InvalidSpotlightRequest, sh.validateContextLimitForMaxSeq(std.math.maxInt(usize), 2, std.math.maxInt(usize)));

    // Raw JSON per_head: true remains bounded to MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS and <= 16 MiB.
    var wide = sh;
    wide.n_global_layers = 64;
    wide.n_q_heads = 16;
    try std.testing.expectEqual(@as(usize, 4_096), wide.maxPerHeadCtxTokens());
    try std.testing.expectError(error.InvalidSpotlightRequest, wide.validateContextLimit(4_097, 2));

    const ctx_len: usize = 2;
    var per_head: [n_heads * ctx_len]f32 = @splat(0.0);
    per_head[0 * ctx_len + 0] = 0.02;
    per_head[0 * ctx_len + 1] = 0.80;
    const entries = [_]spotlight_types.SpotlightTokenLineEntry{
        .{ .offset = 0, .len = 1 },
        .{ .offset = 1, .len = 1 },
    };
    const weights = [_]spotlight_types.SpotlightTokenLineWeight{
        .{ .line_idx = 0, .weight = 1.0 },
        .{ .line_idx = 1, .weight = 1.0 },
    };

    const res = try sh.scoreTokensAndLines(a, &per_head, ctx_len, 2, &entries, &weights);
    defer a.free(res.token_scores);
    defer a.free(res.line_scores);
    try std.testing.expect(res.line_scores[0] < 0.15);
    try std.testing.expect(res.line_scores[1] > 0.90);
    try std.testing.expect(res.token_scores[1] > res.token_scores[0]);

    var lin_only = sh;
    lin_only.mlp_hidden = 0;
    try lin_only.validateContextLimitForMaxSeq(1_048_576, 2, 1_048_576);
    const w_toks = [_]f32{ 0.1, 3.0 };
    const lin_probs = try lin_only.calibrateWeightedLines(a, &w_toks, 2, &entries, &weights);
    defer a.free(lin_probs);
    try std.testing.expect(lin_probs[0] < 0.20 and lin_probs[1] > 0.60);
}

test "formatSiblingSpotlightHeadPath handles bare filenames and nested paths" {
    const a = std.testing.allocator;
    const bare = try formatSiblingSpotlightHeadPath(a, "model.hix2pack");
    defer a.free(bare);
    try std.testing.expectEqualStrings("./spotlight_head.safetensors", bare);

    const nested = try formatSiblingSpotlightHeadPath(a, "/weights/qwen4/model.hix2pack");
    defer a.free(nested);
    try std.testing.expectEqualStrings("/weights/qwen4/spotlight_head.safetensors", nested);
}

test "SpotlightHead.loadFromFileForShape accepts both .safetensors file and adapter subfolder" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const n_layers: usize = 10;
    const n_q_heads: usize = 16;
    var hw: [n_layers * n_q_heads]f32 = @splat(1.0 / 160.0);
    const st_bytes = try appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ n_layers, n_q_heads }, .vals = &hw },
    });
    defer a.free(st_bytes);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "spotlight_head.safetensors", .data = st_bytes });
    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir_path);
    const file_path = try std.fmt.allocPrint(a, "{s}/spotlight_head.safetensors", .{dir_path});
    defer a.free(file_path);

    var sh_dir = try SpotlightHead.loadFromFileForShape(a, std.testing.io, dir_path, n_layers, n_q_heads);
    defer sh_dir.deinit();
    var sh_file = try SpotlightHead.loadFromFileForShape(a, std.testing.io, file_path, n_layers, n_q_heads);
    defer sh_file.deinit();
    try std.testing.expectEqual(sh_file.n_global_layers, sh_dir.n_global_layers);
    try std.testing.expectEqual(sh_file.n_q_heads, sh_dir.n_q_heads);

    const detected = (try autoDetectSpotlightHeadPath(a, std.testing.io, dir_path)) orelse return error.TestUnexpectedResult;
    defer a.free(detected);
    try std.testing.expectEqualStrings(file_path, detected);
}
