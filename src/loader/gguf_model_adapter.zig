// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Declarative GGUF -> `.hix2pack` / direct-load engine driven by compact
//! per-model `ModelGgufSpec` tables (~40-120 lines per architecture).
//!
//! Supports all 16 native GGML quantized formats (`IQ4_NL`, `IQ4_XS`, `Q4_K`,
//! `Q5_K`, `Q6_K`, `Q8_0`, `Q2_K`, `Q3_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
//! `IQ3_XXS`, `IQ3_S`, `IQ1_S`, `IQ1_M`, `MXFP4`) plus unquantized `F16`/
//! `BF16`/`F32`, heterogeneous per-layer / per-tensor Unsloth `UD` checkpoints,
//! 3D MoE expert stacks (including mixed-quant `gate_exps` + `up_exps` fusion),
//! and cross-platform multi-shard (`-00001-of-0000N.gguf`) discovery.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const st = @import("safetensors.zig");
const gguf = @import("gguf.zig");
const ggml_quant = @import("ggml_quant.zig");
const hix2pack = @import("hix2pack.zig");
const model_config = @import("model_config.zig");

// ---------------------------------------------------------------------------
// Cross-Platform Multi-Shard GGUF Directory & Metadata Access
// ---------------------------------------------------------------------------

pub const GgufTensorLoc = struct {
    shard: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
    data: []const u8,
};

pub const SplitShardTag = struct {
    prefix: []const u8,
    idx: u32,
    total: u32,
};

pub fn parseSplitShardFilename(name: []const u8) ?SplitShardTag {
    if (!std.mem.endsWith(u8, name, ".gguf")) return null;
    const stem = name[0 .. name.len - ".gguf".len];
    const of_pos = std.mem.lastIndexOf(u8, stem, "-of-") orelse return null;
    const total_str = stem[of_pos + "-of-".len ..];
    if (total_str.len == 0) return null;
    const total = std.fmt.parseInt(u32, total_str, 10) catch return null;
    const before_of = stem[0..of_pos];
    const dash_pos = std.mem.lastIndexOfScalar(u8, before_of, '-') orelse return null;
    const idx_str = before_of[dash_pos + 1 ..];
    if (idx_str.len == 0) return null;
    const idx = std.fmt.parseInt(u32, idx_str, 10) catch return null;
    if (idx == 0 or total == 0 or idx > total) return null;
    return .{
        .prefix = before_of[0..dash_pos],
        .idx = idx,
        .total = total,
    };
}

fn freePathList(allocator: std.mem.Allocator, list: *std.ArrayList([]u8)) void {
    for (list.items) |p| allocator.free(p);
    list.deinit(allocator);
}

pub fn listGgufFilesInDir(allocator: std.mem.Allocator, dir_path: []const u8) ![][]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return error.OpenFailed;
    defer dir.close(io);

    var files = std.ArrayList([]u8).empty;
    errdefer freePathList(allocator, &files);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.name.len == 0 or entry.name[0] == '.') continue;
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
        const full = try std.fmt.allocPrint(allocator, "{s}/{s}", .{
            std.mem.trimEnd(u8, dir_path, "/"),
            entry.name,
        });
        try files.append(allocator, full);
    }

    if (files.items.len == 0) return error.NoGgufFiles;
    std.mem.sort([]u8, files.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);
    return files.toOwnedSlice(allocator);
}

pub fn validateShardGroup(paths: []const []u8) !void {
    if (paths.len == 0) return error.NoGgufFiles;
    const first_base = std.fs.path.basename(paths[0]);
    if (parseSplitShardFilename(first_base)) |tag0| {
        if (paths.len != tag0.total) return error.MissingGgufShard;
        for (paths, 0..) |p, i| {
            const base = std.fs.path.basename(p);
            const tag = parseSplitShardFilename(base) orelse return error.MissingGgufShard;
            if (!std.mem.eql(u8, tag.prefix, tag0.prefix) or
                tag.total != tag0.total or
                tag.idx != @as(u32, @intCast(i + 1)))
            {
                return error.MissingGgufShard;
            }
        }
    } else if (paths.len > 1) {
        return error.AmbiguousGgufDirectory;
    }
}

pub fn discoverGgufShards(allocator: std.mem.Allocator, path: []const u8) ![][]u8 {
    if (std.mem.endsWith(u8, path, ".gguf")) {
        const base = std.fs.path.basename(path);
        const dir_path = std.fs.path.dirname(path) orelse ".";
        if (parseSplitShardFilename(base)) |tag| {
            const all_in_dir = try listGgufFilesInDir(allocator, dir_path);
            defer {
                for (all_in_dir) |p| allocator.free(p);
                allocator.free(all_in_dir);
            }
            var matched = std.ArrayList([]u8).empty;
            errdefer freePathList(allocator, &matched);
            var found_requested = false;
            for (all_in_dir) |cand| {
                const cbase = std.fs.path.basename(cand);
                if (parseSplitShardFilename(cbase)) |ctag| {
                    if (ctag.total == tag.total and std.mem.eql(u8, ctag.prefix, tag.prefix)) {
                        if (std.mem.eql(u8, cbase, base)) found_requested = true;
                        try matched.append(allocator, try allocator.dupe(u8, cand));
                    }
                }
            }
            if (!found_requested) return error.FileNotFound;
            const out = try matched.toOwnedSlice(allocator);
            errdefer {
                for (out) |p| allocator.free(p);
                allocator.free(out);
            }
            try validateShardGroup(out);
            return out;
        }
        const out = try allocator.alloc([]u8, 1);
        out[0] = try allocator.dupe(u8, path);
        return out;
    }

    const out = try listGgufFilesInDir(allocator, path);
    errdefer {
        for (out) |p| allocator.free(p);
        allocator.free(out);
    }
    try validateShardGroup(out);
    return out;
}

pub fn isGgufSourcePath(allocator: std.mem.Allocator, path: []const u8) bool {
    if (std.mem.endsWith(u8, path, ".gguf")) return true;
    const files = listGgufFilesInDir(allocator, path) catch return false;
    defer {
        for (files) |p| allocator.free(p);
        allocator.free(files);
    }
    return files.len > 0;
}

pub fn detectGgufArchitecture(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    const paths = try discoverGgufShards(allocator, path);
    defer {
        for (paths) |p| allocator.free(p);
        allocator.free(paths);
    }
    var gf = try gguf.GgufFile.open(allocator, paths[0]);
    defer gf.deinit();
    const arch = gf.getString("general.architecture") orelse return error.MissingGgufArchitecture;
    return allocator.dupe(u8, arch);
}

fn metaAsU64(v: gguf.MetadataValue) ?u64 {
    return switch (v) {
        .u8_t => |x| x,
        .u16_t => |x| x,
        .u32_t => |x| x,
        .u64_t => |x| x,
        .i8_t => |x| if (x >= 0) @intCast(x) else null,
        .i16_t => |x| if (x >= 0) @intCast(x) else null,
        .i32_t => |x| if (x >= 0) @intCast(x) else null,
        .i64_t => |x| if (x >= 0) @intCast(x) else null,
        else => null,
    };
}

pub const GgufDir = struct {
    allocator: std.mem.Allocator,
    shard_paths: [][]u8,
    shards: []gguf.GgufFile,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !GgufDir {
        const paths = try discoverGgufShards(allocator, path);
        errdefer {
            for (paths) |p| allocator.free(p);
            allocator.free(paths);
        }
        var shards = try allocator.alloc(gguf.GgufFile, paths.len);
        var opened: usize = 0;
        errdefer {
            for (0..opened) |i| shards[i].deinit();
            allocator.free(shards);
        }
        for (paths, 0..) |p, i| {
            shards[i] = try gguf.GgufFile.open(allocator, p);
            opened = i + 1;
        }
        return .{
            .allocator = allocator,
            .shard_paths = paths,
            .shards = shards,
        };
    }

    pub fn deinit(self: *GgufDir) void {
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        for (self.shard_paths) |p| self.allocator.free(p);
        self.allocator.free(self.shard_paths);
    }

    pub fn findTensor(self: *const GgufDir, name: []const u8) ?GgufTensorLoc {
        for (self.shards) |*s| {
            if (s.findTensor(name)) |info| {
                return .{ .shard = s, .info = info, .data = s.tensorData(info) };
            }
        }
        return null;
    }

    pub fn getTensorReq(self: *const GgufDir, name: []const u8) !GgufTensorLoc {
        return self.findTensor(name) orelse error.MissingGgufTensor;
    }

    pub fn getKv(self: *const GgufDir, key: []const u8) ?*const gguf.MetadataValue {
        for (self.shards) |*s| {
            if (s.getValue(key)) |v| return v;
        }
        return null;
    }

    pub fn getString(self: *const GgufDir, key: []const u8) ?[]const u8 {
        const v = self.getKv(key) orelse return null;
        return switch (v.*) {
            .string_t => |s| s,
            else => null,
        };
    }

    pub fn getU64(self: *const GgufDir, key: []const u8) ?u64 {
        const v = self.getKv(key) orelse return null;
        return metaAsU64(v.*);
    }

    pub fn getU32(self: *const GgufDir, key: []const u8) ?u32 {
        const val = self.getU64(key) orelse return null;
        if (val > std.math.maxInt(u32)) return null;
        return @intCast(val);
    }

    pub fn getF64(self: *const GgufDir, key: []const u8) ?f64 {
        const v = self.getKv(key) orelse return null;
        return switch (v.*) {
            .f32_t => |f| @floatCast(f),
            .f64_t => |f| f,
            else => null,
        };
    }

    pub fn getBool(self: *const GgufDir, key: []const u8) ?bool {
        const v = self.getKv(key) orelse return null;
        return switch (v.*) {
            .bool_t => |b| b,
            else => null,
        };
    }

    pub fn firstPositiveScalarOrArrU32(self: *const GgufDir, key: []const u8) ?u32 {
        const v = self.getKv(key) orelse return null;
        switch (v.*) {
            .array_t => |arr| {
                var best: u32 = 0;
                for (arr.items) |it| {
                    const x = metaAsU64(it) orelse continue;
                    if (x > 0 and x <= std.math.maxInt(u32)) {
                        const xu: u32 = @intCast(x);
                        if (xu > best) best = xu;
                    }
                }
                return if (best > 0) best else null;
            },
            else => {
                const val = metaAsU64(v.*) orelse return null;
                if (val == 0 or val > std.math.maxInt(u32)) return null;
                return @intCast(val);
            },
        }
    }

    pub fn computeSourceId(self: *const GgufDir) [32]u8 {
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("hix2-gguf-adapter-v1:");
        for (self.shard_paths, self.shards) |sp, *sh| {
            hasher.update(std.fs.path.basename(sp));
            var len_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_buf, sh.raw_slice.len, .little);
            hasher.update(&len_buf);
            std.mem.writeInt(u64, &len_buf, sh.tensors.len, .little);
            hasher.update(&len_buf);
            std.mem.writeInt(u64, &len_buf, sh.data_offset, .little);
            hasher.update(&len_buf);
            const hdr_n = @min(sh.data_offset, sh.raw_slice.len);
            hasher.update(sh.raw_slice[0..hdr_n]);
            const pay_n = @min(hdr_n + 4096, sh.raw_slice.len);
            hasher.update(sh.raw_slice[hdr_n..pay_n]);
            if (sh.raw_slice.len > 4096) {
                const mid_start = (sh.raw_slice.len - 4096) / 2;
                const mid_n = @min(@as(usize, 4096), sh.raw_slice.len - mid_start);
                hasher.update(sh.raw_slice[mid_start .. mid_start + mid_n]);
                hasher.update(sh.raw_slice[sh.raw_slice.len - 4096 ..]);
            }
        }
        var out: [32]u8 = undefined;
        hasher.final(&out);
        return out;
    }
};

// ---------------------------------------------------------------------------
// Declarative `ModelGgufSpec` Schema (~40-120 lines per model architecture)
// ---------------------------------------------------------------------------

pub const ShardRule = enum {
    replicated,
    row_shard,
    col_shard,
    split_half_row_shard,
    expert_shard,
};

pub const TensorTransform = enum {
    /// Repack 2D GGUF weight `[K, R]` into a single-slice `GGMLBLB1` blob
    /// (preserves native GGML quant across all 16 formats; quantizes F16/BF16/F32 -> Q8_0).
    ggml_blob,
    /// Repack 3D MoE tensor `[K, R, E]` into an E-slice `GGMLBLB1` blob.
    moe_3d_ggml_blob,
    /// Fuse paired 3D MoE tensors (`gguf_pattern` = gate, `gguf_aux_pattern` = up)
    /// into a single E-slice `[2*inter, H]` `GGMLBLB1` blob (handles heterogeneous UD quants).
    moe_3d_gate_up_ggml_blob,
    /// Decode 2D/1D tensor to FP16.
    f16_tensor,
    /// Decode 1D norm tensor to FP16 with `+1.0` centered RMSNorm baking.
    f16_norm_centered,
    /// Decode 1D tensor to FP32.
    f32_tensor,
    /// Quantize 2D embedding `[H, V]` into paired `<pack_name>.row_i8` + `<pack_name>.row_scale`.
    embed_row_i8,
};

pub const LayerPredicate = enum {
    all,
    attn_only,
    gdn_only,
    moe_only,
    dense_ffn_only,
};

pub const GlobalTensorRule = struct {
    pack_name: []const u8,
    gguf_name: []const u8,
    fallback_gguf_name: ?[]const u8 = null,
    transform: TensorTransform,
    shard: ShardRule = .replicated,
    optional: bool = false,
};

pub const LayerTensorRule = struct {
    /// Output entry suffix (formatted as `L{d}.<pack_suffix>`).
    pack_suffix: []const u8,
    /// GGUF tensor suffix (formatted as `blk.{d}.<gguf_suffix>`).
    gguf_suffix: []const u8,
    /// Secondary GGUF suffix (e.g. `ffn_up_exps.weight` for `.moe_3d_gate_up_ggml_blob`).
    gguf_aux_suffix: ?[]const u8 = null,
    fallback_gguf_suffix: ?[]const u8 = null,
    transform: TensorTransform,
    shard: ShardRule = .replicated,
    predicate: LayerPredicate = .all,
    optional: bool = false,
};

pub const ModelGgufSpec = struct {
    /// Primary GGUF `general.architecture` string (e.g. `"qwen4exp"`, `"gemma3"`, `"mistral"`).
    arch_key: []const u8,
    /// Alternate GGUF architecture aliases that share this spec.
    arch_aliases: []const []const u8 = &.{},
    model_arch: model_config.ModelArch,
    pack_flags: u32,
    global_tensors: []const GlobalTensorRule,
    layer_tensors: []const LayerTensorRule,

    pub fn matchesArch(self: *const ModelGgufSpec, arch: []const u8) bool {
        if (std.mem.eql(u8, self.arch_key, arch)) return true;
        for (self.arch_aliases) |al| {
            if (std.mem.eql(u8, al, arch)) return true;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Built-In Declarative Flagship Specs (~40-65 lines each)
// ---------------------------------------------------------------------------

pub const SPEC_MISTRAL5 = ModelGgufSpec{
    .arch_key = "mistral3",
    .arch_aliases = &.{"mistral"},
    .model_arch = .mistral5,
    .pack_flags = hix2pack.PACK_FLAG_ARCH_MISTRAL5 | hix2pack.PACK_FLAG_GGML | hix2pack.PACK_FLAG_SINGLE_COPY_MOE,
    .global_tensors = &.{
        .{ .pack_name = "embed", .gguf_name = "token_embd.weight", .transform = .embed_row_i8, .shard = .replicated },
        .{ .pack_name = "final_norm", .gguf_name = "output_norm.weight", .transform = .f16_tensor },
        .{ .pack_name = "lm_head.ggmlblob", .gguf_name = "output.weight", .fallback_gguf_name = "token_embd.weight", .transform = .ggml_blob, .shard = .row_shard },
    },
    .layer_tensors = &.{
        .{ .pack_suffix = "input_norm", .gguf_suffix = "attn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "post_attn_norm", .gguf_suffix = "ffn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "attn.q_proj.ggmlblob", .gguf_suffix = "attn_q.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.k_proj.ggmlblob", .gguf_suffix = "attn_k.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.v_proj.ggmlblob", .gguf_suffix = "attn_v.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.o_proj.ggmlblob", .gguf_suffix = "attn_output.weight", .transform = .ggml_blob, .shard = .col_shard },
        .{ .pack_suffix = "ffn.gate.ggmlblob", .gguf_suffix = "ffn_gate.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .dense_ffn_only, .optional = true },
        .{ .pack_suffix = "ffn.up.ggmlblob", .gguf_suffix = "ffn_up.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .dense_ffn_only, .optional = true },
        .{ .pack_suffix = "ffn.down.ggmlblob", .gguf_suffix = "ffn_down.weight", .transform = .ggml_blob, .shard = .col_shard, .predicate = .dense_ffn_only, .optional = true },
        .{ .pack_suffix = "moe.router", .gguf_suffix = "ffn_gate_inp.weight", .transform = .f16_tensor, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "moe.w13.ggmlblob", .gguf_suffix = "ffn_gate_exps.weight", .gguf_aux_suffix = "ffn_up_exps.weight", .transform = .moe_3d_gate_up_ggml_blob, .shard = .split_half_row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "moe.w2.ggmlblob", .gguf_suffix = "ffn_down_exps.weight", .transform = .moe_3d_ggml_blob, .shard = .col_shard, .predicate = .moe_only, .optional = true },
    },
};

pub const SPEC_GLIMMER = ModelGgufSpec{
    .arch_key = "gemma3",
    .arch_aliases = &.{"muse_glimmer"},
    .model_arch = .muse_glimmer,
    .pack_flags = hix2pack.PACK_FLAG_GGML,
    .global_tensors = &.{
        .{ .pack_name = "embed", .gguf_name = "token_embd.weight", .transform = .embed_row_i8 },
        .{ .pack_name = "final_norm", .gguf_name = "output_norm.weight", .transform = .f16_norm_centered },
        .{ .pack_name = "lm_head.ggmlblob", .gguf_name = "output.weight", .fallback_gguf_name = "token_embd.weight", .transform = .ggml_blob, .shard = .row_shard },
    },
    .layer_tensors = &.{
        .{ .pack_suffix = "input_norm", .gguf_suffix = "attn_norm.weight", .transform = .f16_norm_centered },
        .{ .pack_suffix = "post_attn_norm", .gguf_suffix = "post_attention_norm.weight", .transform = .f16_norm_centered, .optional = true },
        .{ .pack_suffix = "pre_ffn_norm", .gguf_suffix = "ffn_norm.weight", .transform = .f16_norm_centered },
        .{ .pack_suffix = "post_ffn_norm", .gguf_suffix = "post_ffw_norm.weight", .transform = .f16_norm_centered, .optional = true },
        .{ .pack_suffix = "attn.q_norm", .gguf_suffix = "attn_q_norm.weight", .transform = .f16_norm_centered, .optional = true },
        .{ .pack_suffix = "attn.k_norm", .gguf_suffix = "attn_k_norm.weight", .transform = .f16_norm_centered, .optional = true },
        .{ .pack_suffix = "attn.q_proj.ggmlblob", .gguf_suffix = "attn_q.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.k_proj.ggmlblob", .gguf_suffix = "attn_k.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.v_proj.ggmlblob", .gguf_suffix = "attn_v.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.o_proj.ggmlblob", .gguf_suffix = "attn_output.weight", .transform = .ggml_blob, .shard = .col_shard },
        .{ .pack_suffix = "mlp.gate.ggmlblob", .gguf_suffix = "ffn_gate.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "mlp.up.ggmlblob", .gguf_suffix = "ffn_up.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "mlp.down.ggmlblob", .gguf_suffix = "ffn_down.weight", .transform = .ggml_blob, .shard = .col_shard },
    },
};

pub const SPEC_DEEPSEEK41 = ModelGgufSpec{
    .arch_key = "deepseek2",
    .arch_aliases = &.{"deepseek4"},
    .model_arch = .deepseek41,
    .pack_flags = hix2pack.PACK_FLAG_ARCH_DEEPSEEK41 | hix2pack.PACK_FLAG_GGML | hix2pack.PACK_FLAG_SINGLE_COPY_MOE,
    .global_tensors = &.{
        .{ .pack_name = "embed", .gguf_name = "token_embd.weight", .transform = .embed_row_i8 },
        .{ .pack_name = "final_norm", .gguf_name = "output_norm.weight", .transform = .f16_tensor },
        .{ .pack_name = "lm_head.ggmlblob", .gguf_name = "output.weight", .fallback_gguf_name = "token_embd.weight", .transform = .ggml_blob, .shard = .row_shard },
    },
    .layer_tensors = &.{
        .{ .pack_suffix = "input_norm", .gguf_suffix = "attn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "post_attn_norm", .gguf_suffix = "ffn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "attn.q_a.ggmlblob", .gguf_suffix = "attn_q_a.weight", .transform = .ggml_blob, .optional = true },
        .{ .pack_suffix = "attn.q_b.ggmlblob", .gguf_suffix = "attn_q_b.weight", .transform = .ggml_blob, .shard = .row_shard, .optional = true },
        .{ .pack_suffix = "attn.kv_a.ggmlblob", .gguf_suffix = "attn_kv_a_mqa.weight", .transform = .ggml_blob, .optional = true },
        .{ .pack_suffix = "attn.kv_b.ggmlblob", .gguf_suffix = "attn_kv_b.weight", .transform = .ggml_blob, .shard = .row_shard, .optional = true },
        .{ .pack_suffix = "attn.o_proj.ggmlblob", .gguf_suffix = "attn_output.weight", .transform = .ggml_blob, .shard = .col_shard },
        .{ .pack_suffix = "moe.router", .gguf_suffix = "ffn_gate_inp.weight", .transform = .f16_tensor, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "moe.w13.ggmlblob", .gguf_suffix = "ffn_gate_exps.weight", .gguf_aux_suffix = "ffn_up_exps.weight", .transform = .moe_3d_gate_up_ggml_blob, .shard = .split_half_row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "moe.w2.ggmlblob", .gguf_suffix = "ffn_down_exps.weight", .transform = .moe_3d_ggml_blob, .shard = .col_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "shared.gate.ggmlblob", .gguf_suffix = "ffn_gate_shexp.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "shared.up.ggmlblob", .gguf_suffix = "ffn_up_shexp.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "shared.down.ggmlblob", .gguf_suffix = "ffn_down_shexp.weight", .transform = .ggml_blob, .shard = .col_shard, .predicate = .moe_only, .optional = true },
    },
};

pub const SPEC_LFM3 = ModelGgufSpec{
    .arch_key = "lfm2",
    .arch_aliases = &.{"lfm3"},
    .model_arch = .lfm3,
    .pack_flags = hix2pack.PACK_FLAG_ARCH_LFM3 | hix2pack.PACK_FLAG_GGML,
    .global_tensors = &.{
        .{ .pack_name = "embed", .gguf_name = "token_embd.weight", .transform = .embed_row_i8 },
        .{ .pack_name = "final_norm", .gguf_name = "output_norm.weight", .transform = .f16_tensor },
        .{ .pack_name = "lm_head.ggmlblob", .gguf_name = "output.weight", .fallback_gguf_name = "token_embd.weight", .transform = .ggml_blob, .shard = .row_shard },
    },
    .layer_tensors = &.{
        .{ .pack_suffix = "input_norm", .gguf_suffix = "attn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "ffn_norm", .gguf_suffix = "ffn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "attn.q_proj.ggmlblob", .gguf_suffix = "attn_q.weight", .transform = .ggml_blob, .shard = .row_shard, .optional = true },
        .{ .pack_suffix = "attn.k_proj.ggmlblob", .gguf_suffix = "attn_k.weight", .transform = .ggml_blob, .shard = .row_shard, .optional = true },
        .{ .pack_suffix = "attn.v_proj.ggmlblob", .gguf_suffix = "attn_v.weight", .transform = .ggml_blob, .shard = .row_shard, .optional = true },
        .{ .pack_suffix = "attn.o_proj.ggmlblob", .gguf_suffix = "attn_output.weight", .transform = .ggml_blob, .shard = .col_shard, .optional = true },
        .{ .pack_suffix = "conv.in_proj.ggmlblob", .gguf_suffix = "shortconv.in_proj.weight", .transform = .ggml_blob, .optional = true },
        .{ .pack_suffix = "conv.out_proj.ggmlblob", .gguf_suffix = "shortconv.out_proj.weight", .transform = .ggml_blob, .optional = true },
        .{ .pack_suffix = "conv.kernel", .gguf_suffix = "shortconv.conv.weight", .transform = .f16_tensor, .optional = true },
        .{ .pack_suffix = "ffn.gate.ggmlblob", .gguf_suffix = "ffn_gate.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "ffn.up.ggmlblob", .gguf_suffix = "ffn_up.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "ffn.down.ggmlblob", .gguf_suffix = "ffn_down.weight", .transform = .ggml_blob, .shard = .col_shard },
    },
};

pub const SPEC_INKLING2 = ModelGgufSpec{
    .arch_key = "llama",
    .arch_aliases = &.{"inkling2"},
    .model_arch = .inkling2_loop,
    .pack_flags = hix2pack.PACK_FLAG_GGML,
    .global_tensors = &.{
        .{ .pack_name = "embed", .gguf_name = "token_embd.weight", .transform = .embed_row_i8 },
        .{ .pack_name = "final_norm", .gguf_name = "output_norm.weight", .transform = .f16_tensor },
        .{ .pack_name = "lm_head.ggmlblob", .gguf_name = "output.weight", .fallback_gguf_name = "token_embd.weight", .transform = .ggml_blob, .shard = .row_shard },
    },
    .layer_tensors = &.{
        .{ .pack_suffix = "input_norm", .gguf_suffix = "attn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "ffn_norm", .gguf_suffix = "ffn_norm.weight", .transform = .f16_tensor },
        .{ .pack_suffix = "attn.q_proj.ggmlblob", .gguf_suffix = "attn_q.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.k_proj.ggmlblob", .gguf_suffix = "attn_k.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.v_proj.ggmlblob", .gguf_suffix = "attn_v.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "attn.o_proj.ggmlblob", .gguf_suffix = "attn_output.weight", .transform = .ggml_blob, .shard = .col_shard },
        .{ .pack_suffix = "ffn.gate.ggmlblob", .gguf_suffix = "ffn_gate.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "ffn.up.ggmlblob", .gguf_suffix = "ffn_up.weight", .transform = .ggml_blob, .shard = .row_shard },
        .{ .pack_suffix = "ffn.down.ggmlblob", .gguf_suffix = "ffn_down.weight", .transform = .ggml_blob, .shard = .col_shard },
    },
};

pub const SPEC_QWEN4_CORE = ModelGgufSpec{
    .arch_key = "qwen4exp",
    .arch_aliases = &.{ "qwen3moe", "qwen3next" },
    .model_arch = .qwen4_moe,
    .pack_flags = hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_GGML | hix2pack.PACK_FLAG_SINGLE_COPY_MOE,
    .global_tensors = &.{
        .{ .pack_name = "embed", .gguf_name = "token_embd.weight", .transform = .embed_row_i8 },
        .{ .pack_name = "final_norm", .gguf_name = "output_norm.weight", .transform = .f16_tensor, .optional = true },
        .{ .pack_name = "lm_head.ggmlblob", .gguf_name = "output.weight", .fallback_gguf_name = "token_embd.weight", .transform = .ggml_blob, .shard = .row_shard },
    },
    .layer_tensors = &.{
        .{ .pack_suffix = "input_norm", .gguf_suffix = "attn_norm.weight", .transform = .f16_tensor, .optional = true },
        .{ .pack_suffix = "ffn_norm", .gguf_suffix = "post_attention_norm.weight", .fallback_gguf_suffix = "ffn_norm.weight", .transform = .f16_tensor, .optional = true },
        .{ .pack_suffix = "attn.q_proj.ggmlblob", .gguf_suffix = "attn_q.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .attn_only, .optional = true },
        .{ .pack_suffix = "attn.k_proj.ggmlblob", .gguf_suffix = "attn_k.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .attn_only, .optional = true },
        .{ .pack_suffix = "attn.v_proj.ggmlblob", .gguf_suffix = "attn_v.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .attn_only, .optional = true },
        .{ .pack_suffix = "attn.o_proj.ggmlblob", .gguf_suffix = "attn_output.weight", .transform = .ggml_blob, .shard = .col_shard, .predicate = .attn_only, .optional = true },
        .{ .pack_suffix = "moe.router", .gguf_suffix = "ffn_gate_inp.weight", .transform = .f16_tensor, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "moe.w13.ggmlblob", .gguf_suffix = "ffn_gate_exps.weight", .gguf_aux_suffix = "ffn_up_exps.weight", .transform = .moe_3d_gate_up_ggml_blob, .shard = .split_half_row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "moe.w2.ggmlblob", .gguf_suffix = "ffn_down_exps.weight", .transform = .moe_3d_ggml_blob, .shard = .col_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "sh_gate.ggmlblob", .gguf_suffix = "ffn_gate_shexp.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "sh_up.ggmlblob", .gguf_suffix = "ffn_up_shexp.weight", .transform = .ggml_blob, .shard = .row_shard, .predicate = .moe_only, .optional = true },
        .{ .pack_suffix = "sh_down.ggmlblob", .gguf_suffix = "ffn_down_shexp.weight", .transform = .ggml_blob, .shard = .col_shard, .predicate = .moe_only, .optional = true },
    },
};

pub const BUILTIN_SPECS: []const *const ModelGgufSpec = &.{
    &SPEC_QWEN4_CORE,
    &SPEC_GLIMMER,
    &SPEC_MISTRAL5,
    &SPEC_DEEPSEEK41,
    &SPEC_LFM3,
    &SPEC_INKLING2,
};

pub fn findSpecForArch(arch: []const u8) ?*const ModelGgufSpec {
    for (BUILTIN_SPECS) |spec| {
        if (spec.matchesArch(arch)) return spec;
    }
    return null;
}

// ---------------------------------------------------------------------------
// Tensor Geometry, Decoding & All-16 GGML Blob Repack Helpers
// ---------------------------------------------------------------------------

pub fn tensorTotalElems(info: *const gguf.TensorInfo) usize {
    var prod: usize = 1;
    for (0..info.n_dims) |d| prod *= @intCast(info.dims[d]);
    return prod;
}

pub fn tensorCols(info: *const gguf.TensorInfo) !u32 {
    if (info.n_dims == 0) return error.ShapeMismatch;
    return @intCast(info.dims[0]);
}

pub fn tensorRows(info: *const gguf.TensorInfo) !u32 {
    if (info.n_dims < 2) return 1;
    return @intCast(info.dims[1]);
}

pub fn tensorExperts(info: *const gguf.TensorInfo) !u32 {
    if (info.n_dims < 3) return error.ShapeMismatch;
    return @intCast(info.dims[2]);
}

/// Decodes any GGUF tensor (`F32`, `F16`, `BF16`, or any of the 16 GGML quant kinds) to `[]f32`.
pub fn decodeTensorToF32Alloc(allocator: std.mem.Allocator, loc: GgufTensorLoc) ![]f32 {
    const n_elems = tensorTotalElems(loc.info);
    const out = try allocator.alloc(f32, n_elems);
    errdefer allocator.free(out);

    switch (loc.info.ggml_type) {
        .f32 => {
            if (loc.data.len < n_elems * 4) return error.TruncatedGgufTensor;
            for (0..n_elems) |i| {
                out[i] = @bitCast(std.mem.readInt(u32, loc.data[i * 4 ..][0..4], .little));
            }
            return out;
        },
        .f16 => {
            if (loc.data.len < n_elems * 2) return error.TruncatedGgufTensor;
            for (0..n_elems) |i| {
                const bits = std.mem.readInt(u16, loc.data[i * 2 ..][0..2], .little);
                out[i] = ggml_quant.f16BitsToF32(bits);
            }
            return out;
        },
        .bf16 => {
            if (loc.data.len < n_elems * 2) return error.TruncatedGgufTensor;
            for (0..n_elems) |i| {
                const bits = std.mem.readInt(u16, loc.data[i * 2 ..][0..2], .little);
                out[i] = @bitCast(@as(u32, bits) << 16);
            }
            return out;
        },
        else => {
            const kind = ggml_quant.GgmlKind.fromGgufType(loc.info.ggml_type) orelse return error.UnsupportedGgmlType;
            const k_cols: usize = @intCast(loc.info.dims[0]);
            const n_rows = n_elems / k_cols;
            const rb = try kind.rowRawBytes(@intCast(k_cols));
            if (loc.data.len < n_rows * rb) return error.TruncatedGgufTensor;
            for (0..n_rows) |r| {
                try ggml_quant.dequantRow(kind, loc.data[r * rb ..][0..rb], out[r * k_cols ..][0..k_cols]);
            }
            return out;
        },
    }
}

pub fn decodeTensorToF16Alloc(allocator: std.mem.Allocator, loc: GgufTensorLoc, add_one: bool) ![]u16 {
    const f32_vals = try decodeTensorToF32Alloc(allocator, loc);
    defer allocator.free(f32_vals);
    const out = try allocator.alloc(u16, f32_vals.len);
    for (f32_vals, 0..) |v, i| {
        out[i] = ggml_quant.f32ToF16Bits(if (add_one) (v + 1.0) else v);
    }
    return out;
}

pub fn effectiveGgmlKind(gt: gguf.GgmlType) !ggml_quant.GgmlKind {
    if (ggml_quant.GgmlKind.fromGgufType(gt)) |k| return k;
    return switch (gt) {
        .f32, .f16, .bf16 => .q8_0,
        else => error.UnsupportedGgmlType,
    };
}

pub fn measureGgmlBlobBytes(kind: ggml_quant.GgmlKind, n_slices: usize, rows: u32, cols: u32) !u64 {
    const bk: u64 = kind.blkElems();
    if (cols == 0 or (cols % bk) != 0) return error.UnalignedKCols;
    const rg: u64 = std.mem.alignForward(u64, rows, ggml_quant.ROW_GROUP) / ggml_quant.ROW_GROUP;
    const n_kb: u64 = cols / bk;
    const blks: u64 = rg * n_kb;
    const per_slice = std.mem.alignForward(u64, blks * kind.qsWordsPerBlk() * 64 * 4, 64) +
        std.mem.alignForward(u64, blks * 64 * kind.dWordBytes(), 64) +
        std.mem.alignForward(u64, blks * kind.scalesWordsPerBlk() * 64 * 4, 64) +
        std.mem.alignForward(u64, blks * kind.auxWordsPerBlk() * 64 * 4, 64);
    const hdr = std.mem.alignForward(u64, 16 + @as(u64, n_slices) * 80, 64);
    return hdr + @as(u64, n_slices) * per_slice;
}

fn repackRowsToSlice(
    allocator: std.mem.Allocator,
    gt: gguf.GgmlType,
    raw_data: []const u8,
    rows: u32,
    cols: u32,
) !ggml_quant.RepackedGgmlSlice {
    if (ggml_quant.GgmlKind.fromGgufType(gt)) |kind| {
        const rb = try kind.rowRawBytes(@intCast(cols));
        if (raw_data.len < @as(usize, rows) * rb) return error.TruncatedGgufTensor;
        return ggml_quant.repack(allocator, kind, raw_data[0 .. @as(usize, rows) * rb], rows, cols);
    }
    // Unquantized F32/F16/BF16 fallback -> Q8_0 (common in mixed Unsloth UD checkpoints).
    const q8_rb = try ggml_quant.GgmlKind.q8_0.rowRawBytes(cols);
    const q8_raw = try allocator.alloc(u8, @as(usize, rows) * q8_rb);
    defer allocator.free(q8_raw);
    const row_f32 = try allocator.alloc(f32, cols);
    defer allocator.free(row_f32);
    for (0..rows) |r| {
        switch (gt) {
            .f32 => {
                for (0..cols) |c| {
                    const off = (r * cols + c) * 4;
                    row_f32[c] = @bitCast(std.mem.readInt(u32, raw_data[off..][0..4], .little));
                }
            },
            .f16 => {
                for (0..cols) |c| {
                    const off = (r * cols + c) * 2;
                    row_f32[c] = ggml_quant.f16BitsToF32(std.mem.readInt(u16, raw_data[off..][0..2], .little));
                }
            },
            .bf16 => {
                for (0..cols) |c| {
                    const off = (r * cols + c) * 2;
                    const bits = std.mem.readInt(u16, raw_data[off..][0..2], .little);
                    row_f32[c] = @bitCast(@as(u32, bits) << 16);
                }
            },
            else => return error.UnsupportedGgmlType,
        }
        try ggml_quant.quantizeRowQ80(row_f32, q8_raw[r * q8_rb ..][0..q8_rb]);
    }
    return ggml_quant.repack(allocator, .q8_0, q8_raw, rows, cols);
}

/// Repacks any 2D GGUF weight `[K, R]` into a single-slice `GGMLBLB1` blob.
pub fn repackTensorToGgmlBlob(allocator: std.mem.Allocator, loc: GgufTensorLoc) ![]u8 {
    const cols = try tensorCols(loc.info);
    const rows = try tensorRows(loc.info);
    var rep = try repackRowsToSlice(allocator, loc.info.ggml_type, loc.data, rows, cols);
    defer rep.deinit(allocator);
    return ggml_quant.buildGgmlBlob(allocator, &.{rep});
}

/// Repacks a 3D MoE GGUF tensor `[K, R, E]` into an E-slice `GGMLBLB1` blob.
pub fn repackMoe3dToGgmlBlob(allocator: std.mem.Allocator, loc: GgufTensorLoc) ![]u8 {
    const cols = try tensorCols(loc.info);
    const rows = try tensorRows(loc.info);
    const n_exp = try tensorExperts(loc.info);
    const exp_bytes: usize = if (ggml_quant.GgmlKind.fromGgufType(loc.info.ggml_type)) |k|
        @as(usize, rows) * (try k.rowRawBytes(cols))
    else switch (loc.info.ggml_type) {
        .f32 => @as(usize, rows) * cols * 4,
        .f16, .bf16 => @as(usize, rows) * cols * 2,
        else => return error.UnsupportedGgmlType,
    };
    if (loc.data.len < @as(usize, n_exp) * exp_bytes) return error.TruncatedGgufTensor;

    const slices = try allocator.alloc(ggml_quant.RepackedGgmlSlice, n_exp);
    var built: usize = 0;
    defer {
        for (0..built) |i| slices[i].deinit(allocator);
        allocator.free(slices);
    }
    for (0..n_exp) |e| {
        slices[e] = try repackRowsToSlice(allocator, loc.info.ggml_type, loc.data[e * exp_bytes ..][0..exp_bytes], rows, cols);
        built = e + 1;
    }
    return ggml_quant.buildGgmlBlob(allocator, slices);
}

/// Fuses paired 3D MoE `gate_exps` and `up_exps` (`[K, inter, E]` each) into an
/// E-slice `[2*inter, K]` `GGMLBLB1` blob. Handles both matching quant kinds
/// (zero-dequant concatenation) and mixed-quant Unsloth UD gate/up pairs
/// (clean `.q8_0` fusion fallback).
pub fn repackMoe3dGateUpToGgmlBlob(
    allocator: std.mem.Allocator,
    gate_loc: GgufTensorLoc,
    up_loc: GgufTensorLoc,
) ![]u8 {
    const cols = try tensorCols(gate_loc.info);
    const inter = try tensorRows(gate_loc.info);
    const n_exp = try tensorExperts(gate_loc.info);
    if ((try tensorCols(up_loc.info)) != cols or
        (try tensorRows(up_loc.info)) != inter or
        (try tensorExperts(up_loc.info)) != n_exp)
    {
        return error.ShapeMismatch;
    }

    const slices = try allocator.alloc(ggml_quant.RepackedGgmlSlice, n_exp);
    var built: usize = 0;
    defer {
        for (0..built) |i| slices[i].deinit(allocator);
        allocator.free(slices);
    }

    const g_kind = ggml_quant.GgmlKind.fromGgufType(gate_loc.info.ggml_type);
    const u_kind = ggml_quant.GgmlKind.fromGgufType(up_loc.info.ggml_type);

    if (g_kind != null and u_kind != null and g_kind.? == u_kind.?) {
        const kind = g_kind.?;
        const rb = try kind.rowRawBytes(@intCast(cols));
        const exp_bytes = @as(usize, inter) * rb;
        if (gate_loc.data.len < @as(usize, n_exp) * exp_bytes or up_loc.data.len < @as(usize, n_exp) * exp_bytes) {
            return error.TruncatedGgufTensor;
        }
        const cat = try allocator.alloc(u8, 2 * exp_bytes);
        defer allocator.free(cat);
        for (0..n_exp) |e| {
            @memcpy(cat[0..exp_bytes], gate_loc.data[e * exp_bytes ..][0..exp_bytes]);
            @memcpy(cat[exp_bytes..][0..exp_bytes], up_loc.data[e * exp_bytes ..][0..exp_bytes]);
            slices[e] = try ggml_quant.repack(allocator, kind, cat, 2 * inter, cols);
            built = e + 1;
        }
    } else {
        // Mixed quant types between gate_exps and up_exps (e.g. UD checkpoint):
        // dequant both to F32 and re-encode fused [2*inter, cols] as Q8_0.
        const g_f32 = try decodeTensorToF32Alloc(allocator, gate_loc);
        defer allocator.free(g_f32);
        const u_f32 = try decodeTensorToF32Alloc(allocator, up_loc);
        defer allocator.free(u_f32);
        const q8_rb = try ggml_quant.GgmlKind.q8_0.rowRawBytes(cols);
        const cat_q8 = try allocator.alloc(u8, 2 * @as(usize, inter) * q8_rb);
        defer allocator.free(cat_q8);
        const exp_elems: usize = @as(usize, inter) * cols;
        for (0..n_exp) |e| {
            for (0..inter) |r| {
                try ggml_quant.quantizeRowQ80(g_f32[e * exp_elems + r * cols ..][0..cols], cat_q8[r * q8_rb ..][0..q8_rb]);
                try ggml_quant.quantizeRowQ80(u_f32[e * exp_elems + r * cols ..][0..cols], cat_q8[(@as(usize, inter) + r) * q8_rb ..][0..q8_rb]);
            }
            slices[e] = try ggml_quant.repack(allocator, .q8_0, cat_q8, 2 * inter, cols);
            built = e + 1;
        }
    }
    return ggml_quant.buildGgmlBlob(allocator, slices);
}

pub fn quantizeEmbedToRowI8(
    allocator: std.mem.Allocator,
    loc: GgufTensorLoc,
) !struct { i8_bytes: []u8, scale_f16: []u16, rows: u32, cols: u32 } {
    const cols = try tensorCols(loc.info);
    const rows = try tensorRows(loc.info);
    const f32_all = try decodeTensorToF32Alloc(allocator, loc);
    defer allocator.free(f32_all);
    const i8_bytes = try allocator.alloc(u8, @as(usize, rows) * cols);
    errdefer allocator.free(i8_bytes);
    const scale_f16 = try allocator.alloc(u16, rows);
    errdefer allocator.free(scale_f16);
    for (0..rows) |r| {
        const row = f32_all[r * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        const sc: f32 = amax / 127.0;
        const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
        scale_f16[r] = ggml_quant.f32ToF16Bits(sc);
        for (row, 0..) |v, c| {
            const q: i8 = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
            i8_bytes[r * cols + c] = @bitCast(q);
        }
    }
    return .{ .i8_bytes = i8_bytes, .scale_f16 = scale_f16, .rows = rows, .cols = cols };
}

// ---------------------------------------------------------------------------
// Declarative Metadata Extraction, Planning & Packing Engine
// ---------------------------------------------------------------------------

pub const ExtractedMeta = struct {
    arch: []u8,
    num_layers: u32,
    hidden_size: u32,
    vocab_size: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    intermediate_size: u32,
    n_routed_experts: u32,
    num_experts_per_tok: u32,
    rms_norm_eps: f64,
    rope_theta: f64,

    pub fn deinit(self: *ExtractedMeta, allocator: std.mem.Allocator) void {
        allocator.free(self.arch);
    }
};

pub fn extractMetadata(allocator: std.mem.Allocator, gd: *const GgufDir) !ExtractedMeta {
    const arch_str = gd.getString("general.architecture") orelse return error.MissingGgufArchitecture;
    var kbuf: [128]u8 = undefined;
    const getU = struct {
        fn call(g: *const GgufDir, buf: *[128]u8, a: []const u8, suffix: []const u8) ?u32 {
            const k = std.fmt.bufPrint(buf, "{s}.{s}", .{ a, suffix }) catch return null;
            return g.getU32(k);
        }
    }.call;
    const getF = struct {
        fn call(g: *const GgufDir, buf: *[128]u8, a: []const u8, suffix: []const u8) ?f64 {
            const k = std.fmt.bufPrint(buf, "{s}.{s}", .{ a, suffix }) catch return null;
            return g.getF64(k);
        }
    }.call;

    const num_layers = getU(gd, &kbuf, arch_str, "block_count") orelse return error.MissingConfigField;
    const hidden_size = getU(gd, &kbuf, arch_str, "embedding_length") orelse return error.MissingConfigField;
    const n_heads = getU(gd, &kbuf, arch_str, "attention.head_count") orelse 1;
    const n_kv_heads = blk: {
        const k = std.fmt.bufPrint(&kbuf, "{s}.attention.head_count_kv", .{arch_str}) catch break :blk n_heads;
        break :blk gd.firstPositiveScalarOrArrU32(k) orelse n_heads;
    };
    const head_dim = getU(gd, &kbuf, arch_str, "attention.key_length") orelse (hidden_size / @max(n_heads, 1));
    const inter = getU(gd, &kbuf, arch_str, "expert_feed_forward_length") orelse
        getU(gd, &kbuf, arch_str, "feed_forward_length") orelse 0;
    const n_exp = getU(gd, &kbuf, arch_str, "expert_count") orelse 0;
    const top_k = getU(gd, &kbuf, arch_str, "expert_used_count") orelse 0;
    const eps = getF(gd, &kbuf, arch_str, "attention.layer_norm_rms_epsilon") orelse 1e-6;
    const theta = getF(gd, &kbuf, arch_str, "rope.freq_base") orelse 10000.0;
    const vocab_size: u32 = getU(gd, &kbuf, arch_str, "vocab_size") orelse blk: {
        if (gd.findTensor("token_embd.weight")) |emb| {
            if (emb.info.n_dims >= 2) break :blk @intCast(emb.info.dims[1]);
        }
        break :blk 0;
    };

    return .{
        .arch = try allocator.dupe(u8, arch_str),
        .num_layers = num_layers,
        .hidden_size = hidden_size,
        .vocab_size = vocab_size,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv_heads,
        .head_dim = head_dim,
        .intermediate_size = inter,
        .n_routed_experts = n_exp,
        .num_experts_per_tok = top_k,
        .rms_norm_eps = eps,
        .rope_theta = theta,
    };
}

pub const PlannedEntry = struct {
    pack_name: []u8,
    dtype: st.DType,
    shape: [8]usize,
    ndim: u8,
    byte_len: u64,
    transform: TensorTransform,
    shard: ShardRule,
    gguf_primary: []u8,
    gguf_aux: ?[]u8 = null,
    is_embed_scale: bool = false,
};

pub const CheckpointPlan = struct {
    entries: []PlannedEntry,
    quant_histogram: [ggml_quant.NUM_KINDS]u32,
    unquantized_count: u32,
    total_payload_bytes: u64,
    num_layers: u32,

    pub fn deinit(self: *CheckpointPlan, allocator: std.mem.Allocator) void {
        for (self.entries) |e| {
            allocator.free(e.pack_name);
            allocator.free(e.gguf_primary);
            if (e.gguf_aux) |ax| allocator.free(ax);
        }
        allocator.free(self.entries);
    }

    pub fn distinctQuantCount(self: *const CheckpointPlan) u32 {
        var c: u32 = 0;
        for (self.quant_histogram) |n| {
            if (n > 0) c += 1;
        }
        return c;
    }
};

fn resolveTensorWithFallback(gd: *const GgufDir, primary: []const u8, fallback: ?[]const u8) ?struct { name: []const u8, loc: GgufTensorLoc } {
    if (gd.findTensor(primary)) |loc| return .{ .name = primary, .loc = loc };
    if (fallback) |fb| {
        if (gd.findTensor(fb)) |loc| return .{ .name = fb, .loc = loc };
    }
    return null;
}

fn recordQuantHist(hist: *[ggml_quant.NUM_KINDS]u32, unquant: *u32, gt: gguf.GgmlType) void {
    if (ggml_quant.GgmlKind.fromGgufType(gt)) |k| {
        hist[@intFromEnum(k)] += 1;
    } else {
        unquant.* += 1;
    }
}

fn appendRuleToPlan(
    allocator: std.mem.Allocator,
    gd: *const GgufDir,
    list: *std.ArrayList(PlannedEntry),
    hist: *[ggml_quant.NUM_KINDS]u32,
    unquant: *u32,
    pack_name: []const u8,
    primary_name: []const u8,
    aux_name: ?[]const u8,
    fallback_name: ?[]const u8,
    transform: TensorTransform,
    shard: ShardRule,
    optional: bool,
) !void {
    const resolved = resolveTensorWithFallback(gd, primary_name, fallback_name) orelse {
        if (optional) return;
        return error.MissingGgufTensor;
    };
    const loc = resolved.loc;
    var shape: [8]usize = @splat(0);

    switch (transform) {
        .embed_row_i8 => {
            const cols = try tensorCols(loc.info);
            const rows = try tensorRows(loc.info);
            recordQuantHist(hist, unquant, loc.info.ggml_type);
            shape[0] = rows;
            shape[1] = cols;
            try list.append(allocator, .{
                .pack_name = try std.fmt.allocPrint(allocator, "{s}.row_i8", .{pack_name}),
                .dtype = .i8,
                .shape = shape,
                .ndim = 2,
                .byte_len = @as(u64, rows) * cols,
                .transform = .embed_row_i8,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
                .is_embed_scale = false,
            });
            var sc_shape: [8]usize = @splat(0);
            sc_shape[0] = rows;
            try list.append(allocator, .{
                .pack_name = try std.fmt.allocPrint(allocator, "{s}.row_scale", .{pack_name}),
                .dtype = .f16,
                .shape = sc_shape,
                .ndim = 1,
                .byte_len = @as(u64, rows) * 2,
                .transform = .embed_row_i8,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
                .is_embed_scale = true,
            });
        },
        .ggml_blob => {
            const cols = try tensorCols(loc.info);
            const rows = try tensorRows(loc.info);
            const kind = try effectiveGgmlKind(loc.info.ggml_type);
            recordQuantHist(hist, unquant, loc.info.ggml_type);
            const blen = try measureGgmlBlobBytes(kind, 1, rows, cols);
            shape[0] = @intCast(blen);
            try list.append(allocator, .{
                .pack_name = try allocator.dupe(u8, pack_name),
                .dtype = .u8,
                .shape = shape,
                .ndim = 1,
                .byte_len = blen,
                .transform = .ggml_blob,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
            });
        },
        .moe_3d_ggml_blob => {
            const cols = try tensorCols(loc.info);
            const rows = try tensorRows(loc.info);
            const n_exp = try tensorExperts(loc.info);
            const kind = try effectiveGgmlKind(loc.info.ggml_type);
            recordQuantHist(hist, unquant, loc.info.ggml_type);
            const blen = try measureGgmlBlobBytes(kind, n_exp, rows, cols);
            shape[0] = @intCast(blen);
            try list.append(allocator, .{
                .pack_name = try allocator.dupe(u8, pack_name),
                .dtype = .u8,
                .shape = shape,
                .ndim = 1,
                .byte_len = blen,
                .transform = .moe_3d_ggml_blob,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
            });
        },
        .moe_3d_gate_up_ggml_blob => {
            const ax_name = aux_name orelse return error.InvalidSpec;
            const up_loc = gd.findTensor(ax_name) orelse {
                if (optional) return;
                return error.MissingGgufTensor;
            };
            const cols = try tensorCols(loc.info);
            const inter = try tensorRows(loc.info);
            const n_exp = try tensorExperts(loc.info);
            recordQuantHist(hist, unquant, loc.info.ggml_type);
            recordQuantHist(hist, unquant, up_loc.info.ggml_type);
            const g_k = ggml_quant.GgmlKind.fromGgufType(loc.info.ggml_type);
            const u_k = ggml_quant.GgmlKind.fromGgufType(up_loc.info.ggml_type);
            const eff_k: ggml_quant.GgmlKind = if (g_k != null and u_k != null and g_k.? == u_k.?) g_k.? else .q8_0;
            const blen = try measureGgmlBlobBytes(eff_k, n_exp, 2 * inter, cols);
            shape[0] = @intCast(blen);
            try list.append(allocator, .{
                .pack_name = try allocator.dupe(u8, pack_name),
                .dtype = .u8,
                .shape = shape,
                .ndim = 1,
                .byte_len = blen,
                .transform = .moe_3d_gate_up_ggml_blob,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
                .gguf_aux = try allocator.dupe(u8, ax_name),
            });
        },
        .f16_tensor, .f16_norm_centered => {
            const elems = tensorTotalElems(loc.info);
            recordQuantHist(hist, unquant, loc.info.ggml_type);
            shape[0] = elems;
            try list.append(allocator, .{
                .pack_name = try allocator.dupe(u8, pack_name),
                .dtype = .f16,
                .shape = shape,
                .ndim = 1,
                .byte_len = @as(u64, elems) * 2,
                .transform = transform,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
            });
        },
        .f32_tensor => {
            const elems = tensorTotalElems(loc.info);
            recordQuantHist(hist, unquant, loc.info.ggml_type);
            shape[0] = elems;
            try list.append(allocator, .{
                .pack_name = try allocator.dupe(u8, pack_name),
                .dtype = .f32,
                .shape = shape,
                .ndim = 1,
                .byte_len = @as(u64, elems) * 4,
                .transform = .f32_tensor,
                .shard = shard,
                .gguf_primary = try allocator.dupe(u8, resolved.name),
            });
        },
    }
}

/// Inspects `gd` against `spec` and computes an exact `CheckpointPlan`
/// (including the 16-kind GGML quant histogram for mixed Unsloth UD checkpoints).
pub fn planCheckpoint(
    allocator: std.mem.Allocator,
    gd: *const GgufDir,
    spec: *const ModelGgufSpec,
) !CheckpointPlan {
    var meta = try extractMetadata(allocator, gd);
    defer meta.deinit(allocator);

    var entries = std.ArrayList(PlannedEntry).empty;
    errdefer {
        for (entries.items) |e| {
            allocator.free(e.pack_name);
            allocator.free(e.gguf_primary);
            if (e.gguf_aux) |ax| allocator.free(ax);
        }
        entries.deinit(allocator);
    }
    var hist: [ggml_quant.NUM_KINDS]u32 = @splat(0);
    var unquant: u32 = 0;

    for (spec.global_tensors) |rule| {
        try appendRuleToPlan(
            allocator,
            gd,
            &entries,
            &hist,
            &unquant,
            rule.pack_name,
            rule.gguf_name,
            null,
            rule.fallback_gguf_name,
            rule.transform,
            rule.shard,
            rule.optional,
        );
    }

    var pbuf: [256]u8 = undefined;
    var gbuf: [256]u8 = undefined;
    var abuf: [256]u8 = undefined;
    var fbuf: [256]u8 = undefined;

    for (0..meta.num_layers) |l| {
        const has_attn_q = gd.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_q.weight", .{l})) != null or
            gd.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.attn_q_a.weight", .{l})) != null;
        const has_moe_router = gd.findTensor(try std.fmt.bufPrint(&gbuf, "blk.{d}.ffn_gate_inp.weight", .{l})) != null;
        for (spec.layer_tensors) |rule| {
            const pred_ok = switch (rule.predicate) {
                .all => true,
                .attn_only => has_attn_q,
                .gdn_only => !has_attn_q,
                .moe_only => has_moe_router,
                .dense_ffn_only => !has_moe_router,
            };
            if (!pred_ok) continue;
            const pname = try std.fmt.bufPrint(&pbuf, "L{d}.{s}", .{ l, rule.pack_suffix });
            const gname = try std.fmt.bufPrint(&gbuf, "blk.{d}.{s}", .{ l, rule.gguf_suffix });
            const aname: ?[]const u8 = if (rule.gguf_aux_suffix) |asfx|
                try std.fmt.bufPrint(&abuf, "blk.{d}.{s}", .{ l, asfx })
            else
                null;
            const fname: ?[]const u8 = if (rule.fallback_gguf_suffix) |fsfx|
                try std.fmt.bufPrint(&fbuf, "blk.{d}.{s}", .{ l, fsfx })
            else
                null;
            try appendRuleToPlan(
                allocator,
                gd,
                &entries,
                &hist,
                &unquant,
                pname,
                gname,
                aname,
                fname,
                rule.transform,
                rule.shard,
                rule.optional,
            );
        }
    }

    var total_bytes: u64 = 0;
    for (entries.items) |e| total_bytes += e.byte_len;
    return .{
        .entries = try entries.toOwnedSlice(allocator),
        .quant_histogram = hist,
        .unquantized_count = unquant,
        .total_payload_bytes = total_bytes,
        .num_layers = meta.num_layers,
    };
}

fn canonicalHfModelType(arch: model_config.ModelArch) []const u8 {
    return switch (arch) {
        .qwen4_moe => "qwen4_moe",
        .muse_glimmer => "muse_glimmer",
        .mistral5 => "mistral5",
        .deepseek41 => "deepseek41",
        .lfm3 => "lfm3",
        .lfm3_vl => "lfm3_vl",
        .lfm3_omni => "lfm3_omni",
        .inkling2_loop => "inkling2_loop",
        .hy41 => "hy_v4_flash",
        .modernbert => "modernbert",
    };
}

/// Synthesizes minimal HF-compatible `config.json` bytes from GGUF metadata + `spec`.
pub fn synthesizeConfigJson(allocator: std.mem.Allocator, gd: *const GgufDir, spec: *const ModelGgufSpec) ![]u8 {
    var meta = try extractMetadata(allocator, gd);
    defer meta.deinit(allocator);
    return std.fmt.allocPrint(
        allocator,
        "{{\"model_type\":\"{s}\",\"num_hidden_layers\":{d},\"hidden_size\":{d},\"vocab_size\":{d},\"num_attention_heads\":{d},\"num_key_value_heads\":{d},\"head_dim\":{d},\"intermediate_size\":{d},\"num_experts\":{d},\"num_experts_per_tok\":{d},\"rms_norm_eps\":{d},\"rope_theta\":{d}}}",
        .{
            canonicalHfModelType(spec.model_arch),
            meta.num_layers,
            meta.hidden_size,
            meta.vocab_size,
            meta.num_attention_heads,
            meta.num_key_value_heads,
            meta.head_dim,
            meta.intermediate_size,
            meta.n_routed_experts,
            meta.num_experts_per_tok,
            meta.rms_norm_eps,
            meta.rope_theta,
        },
    );
}

/// Streams a GGUF checkpoint into a verified `.hix2pack` file driven purely by `spec`.
pub fn packFromSpec(
    allocator: std.mem.Allocator,
    gd: *const GgufDir,
    spec: *const ModelGgufSpec,
    out_pack_path: []const u8,
) !hix2pack.Hix2PackHeader {
    var meta = try extractMetadata(allocator, gd);
    defer meta.deinit(allocator);
    var plan = try planCheckpoint(allocator, gd, spec);
    defer plan.deinit(allocator);

    const cfg_json = try synthesizeConfigJson(allocator, gd, spec);
    defer allocator.free(cfg_json);
    const src_id = gd.computeSourceId();

    var pack_items = try allocator.alloc(hix2pack.PackPlanItem, plan.entries.len + 2);
    defer allocator.free(pack_items);

    const src_id_shape = [_]usize{32};
    const cfg_shape = [_]usize{cfg_json.len};
    pack_items[0] = .{ .name = "meta.source_id", .dtype = .u8, .shape = &src_id_shape, .byte_len = 32 };
    pack_items[1] = .{ .name = "meta.config_json", .dtype = .u8, .shape = &cfg_shape, .byte_len = cfg_json.len };
    for (plan.entries, 0..) |*e, i| {
        pack_items[2 + i] = .{
            .name = e.pack_name,
            .dtype = e.dtype,
            .shape = e.shape[0..e.ndim],
            .byte_len = e.byte_len,
        };
    }

    const pack_meta = hix2pack.ModelMeta{
        .hidden_size = meta.hidden_size,
        .num_layers = meta.num_layers,
        .vocab_size = meta.vocab_size,
        .n_experts = meta.n_routed_experts,
        .intermediate_size = meta.intermediate_size,
        .flags = spec.pack_flags,
    };

    var writer = try hix2pack.PackStreamWriter.begin(allocator, out_pack_path, pack_meta, pack_items);
    defer writer.deinit();

    try writer.writeNextEntry("meta.source_id", &src_id);
    try writer.writeNextEntry("meta.config_json", cfg_json);

    var i: usize = 0;
    while (i < plan.entries.len) {
        const e = &plan.entries[i];
        const loc = try gd.getTensorReq(e.gguf_primary);
        switch (e.transform) {
            .embed_row_i8 => {
                const emb = try quantizeEmbedToRowI8(allocator, loc);
                defer {
                    allocator.free(emb.i8_bytes);
                    allocator.free(emb.scale_f16);
                }
                try writer.writeNextEntry(e.pack_name, emb.i8_bytes);
                if (i + 1 < plan.entries.len and plan.entries[i + 1].is_embed_scale) {
                    try writer.writeNextEntry(plan.entries[i + 1].pack_name, std.mem.sliceAsBytes(emb.scale_f16));
                    i += 2;
                } else {
                    i += 1;
                }
            },
            .ggml_blob => {
                const blob = try repackTensorToGgmlBlob(allocator, loc);
                defer allocator.free(blob);
                try writer.writeNextEntry(e.pack_name, blob);
                i += 1;
            },
            .moe_3d_ggml_blob => {
                const blob = try repackMoe3dToGgmlBlob(allocator, loc);
                defer allocator.free(blob);
                try writer.writeNextEntry(e.pack_name, blob);
                i += 1;
            },
            .moe_3d_gate_up_ggml_blob => {
                const up_loc = try gd.getTensorReq(e.gguf_aux.?);
                const blob = try repackMoe3dGateUpToGgmlBlob(allocator, loc, up_loc);
                defer allocator.free(blob);
                try writer.writeNextEntry(e.pack_name, blob);
                i += 1;
            },
            .f16_tensor, .f16_norm_centered => {
                const vals = try decodeTensorToF16Alloc(allocator, loc, e.transform == .f16_norm_centered);
                defer allocator.free(vals);
                try writer.writeNextEntry(e.pack_name, std.mem.sliceAsBytes(vals));
                i += 1;
            },
            .f32_tensor => {
                const vals = try decodeTensorToF32Alloc(allocator, loc);
                defer allocator.free(vals);
                try writer.writeNextEntry(e.pack_name, std.mem.sliceAsBytes(vals));
                i += 1;
            },
        }
    }

    return writer.finish();
}

// ---------------------------------------------------------------------------
// Cross-Platform Unit Tests
// ---------------------------------------------------------------------------

test "split-shard filename parsing and builtin ModelGgufSpec registry" {
    const t = std.testing;
    const tag = parseSplitShardFilename("Qwen4-UD-IQ2_XXS-00002-of-00005.gguf").?;
    try t.expectEqualStrings("Qwen4-UD-IQ2_XXS", tag.prefix);
    try t.expectEqual(@as(u32, 2), tag.idx);
    try t.expectEqual(@as(u32, 5), tag.total);
    try t.expect(parseSplitShardFilename("single-file.gguf") == null);

    try t.expectEqual(model_config.ModelArch.qwen4_moe, findSpecForArch("qwen4exp").?.model_arch);
    try t.expectEqual(model_config.ModelArch.muse_glimmer, findSpecForArch("gemma3").?.model_arch);
    try t.expectEqual(model_config.ModelArch.mistral5, findSpecForArch("mistral3").?.model_arch);
    try t.expectEqual(model_config.ModelArch.deepseek41, findSpecForArch("deepseek2").?.model_arch);
    try t.expectEqual(model_config.ModelArch.lfm3, findSpecForArch("lfm2").?.model_arch);
    try t.expectEqual(model_config.ModelArch.inkling2_loop, findSpecForArch("llama").?.model_arch);
}

fn appendTestGgufStr(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, s: []const u8) !void {
    var lbuf: [8]u8 = undefined;
    std.mem.writeInt(u64, &lbuf, s.len, .little);
    try buf.appendSlice(alloc, &lbuf);
    try buf.appendSlice(alloc, s);
}

fn appendTestGgufKvStr(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, key: []const u8, val: []const u8) !void {
    try appendTestGgufStr(buf, alloc, key);
    var tbuf: [4]u8 = undefined;
    std.mem.writeInt(u32, &tbuf, @intFromEnum(gguf.GgufValueType.string_t), .little);
    try buf.appendSlice(alloc, &tbuf);
    try appendTestGgufStr(buf, alloc, val);
}

fn appendTestGgufKvU32(buf: *std.ArrayList(u8), alloc: std.mem.Allocator, key: []const u8, val: u32) !void {
    try appendTestGgufStr(buf, alloc, key);
    var tbuf: [4]u8 = undefined;
    std.mem.writeInt(u32, &tbuf, @intFromEnum(gguf.GgufValueType.u32_t), .little);
    try buf.appendSlice(alloc, &tbuf);
    std.mem.writeInt(u32, &tbuf, val, .little);
    try buf.appendSlice(alloc, &tbuf);
}

const SynthTensor = struct {
    name: []const u8,
    dims: []const u64,
    ggml_type: gguf.GgmlType,
    data: []u8,
};

fn buildSynthGgufBytes(allocator: std.mem.Allocator, arch: []const u8, n_layers: u32, hidden: u32, inter: u32, n_exp: u32, vocab: u32, tensors: []const SynthTensor) ![]u8 {
    var buf = std.ArrayList(u8).empty;
    errdefer buf.deinit(allocator);

    // GGUF v3 header: magic, version=3, n_tensors, n_kv=9
    try buf.appendSlice(allocator, "GGUF");
    var u32b: [4]u8 = undefined;
    var u64b: [8]u8 = undefined;
    std.mem.writeInt(u32, &u32b, 3, .little);
    try buf.appendSlice(allocator, &u32b);
    std.mem.writeInt(u64, &u64b, tensors.len, .little);
    try buf.appendSlice(allocator, &u64b);
    std.mem.writeInt(u64, &u64b, 9, .little);
    try buf.appendSlice(allocator, &u64b);

    var kbuf: [128]u8 = undefined;
    try appendTestGgufKvStr(&buf, allocator, "general.architecture", arch);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.block_count", .{arch}), n_layers);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.embedding_length", .{arch}), hidden);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.vocab_size", .{arch}), vocab);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.attention.head_count", .{arch}), 4);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.attention.head_count_kv", .{arch}), 2);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.feed_forward_length", .{arch}), inter);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.expert_count", .{arch}), n_exp);
    try appendTestGgufKvU32(&buf, allocator, try std.fmt.bufPrint(&kbuf, "{s}.expert_used_count", .{arch}), 2);

    // Tensor directory with 32-byte payload alignment
    var rel_off: u64 = 0;
    for (tensors) |ten| {
        try appendTestGgufStr(&buf, allocator, ten.name);
        std.mem.writeInt(u32, &u32b, @intCast(ten.dims.len), .little);
        try buf.appendSlice(allocator, &u32b);
        for (ten.dims) |d| {
            std.mem.writeInt(u64, &u64b, d, .little);
            try buf.appendSlice(allocator, &u64b);
        }
        std.mem.writeInt(u32, &u32b, @intFromEnum(ten.ggml_type), .little);
        try buf.appendSlice(allocator, &u32b);
        std.mem.writeInt(u64, &u64b, rel_off, .little);
        try buf.appendSlice(allocator, &u64b);
        rel_off = std.mem.alignForward(u64, rel_off + ten.data.len, 32);
    }

    // Pad header to 32-byte alignment
    const pad0 = std.mem.alignForward(usize, buf.items.len, 32) - buf.items.len;
    try buf.appendNTimes(allocator, 0, pad0);

    // Append tensor payloads with 32-byte alignment
    for (tensors) |ten| {
        try buf.appendSlice(allocator, ten.data);
        const pad = std.mem.alignForward(usize, ten.data.len, 32) - ten.data.len;
        try buf.appendNTimes(allocator, 0, pad);
    }

    return buf.toOwnedSlice(allocator);
}

fn makeQuantPayload(allocator: std.mem.Allocator, kind: ggml_quant.GgmlKind, rows: usize, cols: usize, seed: u32) ![]u8 {
    const rb = try kind.rowRawBytes(@intCast(cols));
    const out = try allocator.alloc(u8, rows * rb);
    errdefer allocator.free(out);
    const row = try allocator.alloc(f32, cols);
    defer allocator.free(row);
    for (0..rows) |r| {
        for (0..cols) |c| {
            row[c] = @sin(@as(f32, @floatFromInt(seed + r * 13 + c * 5)) * 0.17) * 0.5;
        }
        try ggml_quant.quantizeRow(kind, row, out[r * rb ..][0..rb]);
    }
    return out;
}

fn makeF16Payload(allocator: std.mem.Allocator, elems: usize, val: f32) ![]u8 {
    const out = try allocator.alloc(u8, elems * 2);
    const bits = ggml_quant.f32ToF16Bits(val);
    for (0..elems) |i| std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    return out;
}

test "declarative ModelGgufSpec packs mixed-quant Unsloth UD 3-layer MoE GGUF cross-platform" {
    const t = std.testing;
    const alloc = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const hidden: u32 = 256;
    const inter: u32 = 256;
    const n_exp: u32 = 2;
    const vocab: u32 = 64;
    const n_layers: u32 = 3;

    var tensors = std.ArrayList(SynthTensor).empty;
    defer {
        for (tensors.items) |ten| {
            alloc.free(ten.name);
            alloc.free(ten.dims);
            alloc.free(ten.data);
        }
        tensors.deinit(alloc);
    }

    const addT = struct {
        fn call(list: *std.ArrayList(SynthTensor), a: std.mem.Allocator, name: []const u8, dims: []const u64, gt: gguf.GgmlType, data: []u8) !void {
            errdefer a.free(data);
            const nc = try a.dupe(u8, name);
            errdefer a.free(nc);
            const dc = try a.dupe(u64, dims);
            errdefer a.free(dc);
            try list.append(a, .{ .name = nc, .dims = dc, .ggml_type = gt, .data = data });
        }
    }.call;

    // Global tensors (Q6_K embed, F16 final_norm, Q8_0 lm_head)
    try addT(&tensors, alloc, "token_embd.weight", &.{ hidden, vocab }, .q6_k, try makeQuantPayload(alloc, .q6_k, vocab, hidden, 1));
    try addT(&tensors, alloc, "output_norm.weight", &.{hidden}, .f16, try makeF16Payload(alloc, hidden, 1.0));
    try addT(&tensors, alloc, "output.weight", &.{ hidden, vocab }, .q8_0, try makeQuantPayload(alloc, .q8_0, vocab, hidden, 2));

    // Per-layer mixed Unsloth UD quant schedule across 3 layers (covers 13 distinct GGML formats!)
    const q_kinds = [3]ggml_quant.GgmlKind{ .iq2_xxs, .iq3_xxs, .mxfp4 };
    const k_kinds = [3]ggml_quant.GgmlKind{ .iq2_xs, .iq3_s, .q2_k };
    const v_kinds = [3]ggml_quant.GgmlKind{ .iq2_s, .iq1_s, .q3_k };
    const o_kinds = [3]ggml_quant.GgmlKind{ .q4_k, .iq1_m, .q6_k };
    const gate_exp_kinds = [3]ggml_quant.GgmlKind{ .iq2_xxs, .q2_k, .iq3_s };
    // Layer 1 deliberately mixes Q2_K gate_exps with Q3_K up_exps to test heterogeneous UD fusion!
    const up_exp_kinds = [3]ggml_quant.GgmlKind{ .iq2_xxs, .q3_k, .iq3_s };
    const down_exp_kinds = [3]ggml_quant.GgmlKind{ .iq1_s, .mxfp4, .iq2_s };

    var nbuf: [128]u8 = undefined;
    for (0..n_layers) |l| {
        const s: u32 = @intCast((l + 1) * 100);
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_norm.weight", .{l}), &.{hidden}, .f16, try makeF16Payload(alloc, hidden, 1.0));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_norm.weight", .{l}), &.{hidden}, .f16, try makeF16Payload(alloc, hidden, 1.0));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_q.weight", .{l}), &.{ hidden, hidden }, q_kinds[l].toGgufType(), try makeQuantPayload(alloc, q_kinds[l], hidden, hidden, s + 1));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_k.weight", .{l}), &.{ hidden, hidden / 2 }, k_kinds[l].toGgufType(), try makeQuantPayload(alloc, k_kinds[l], hidden / 2, hidden, s + 2));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_v.weight", .{l}), &.{ hidden, hidden / 2 }, v_kinds[l].toGgufType(), try makeQuantPayload(alloc, v_kinds[l], hidden / 2, hidden, s + 3));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.attn_output.weight", .{l}), &.{ hidden, hidden }, o_kinds[l].toGgufType(), try makeQuantPayload(alloc, o_kinds[l], hidden, hidden, s + 4));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_inp.weight", .{l}), &.{ hidden, n_exp }, .f16, try makeF16Payload(alloc, hidden * n_exp, 0.25));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_gate_exps.weight", .{l}), &.{ hidden, inter, n_exp }, gate_exp_kinds[l].toGgufType(), try makeQuantPayload(alloc, gate_exp_kinds[l], inter * n_exp, hidden, s + 5));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_up_exps.weight", .{l}), &.{ hidden, inter, n_exp }, up_exp_kinds[l].toGgufType(), try makeQuantPayload(alloc, up_exp_kinds[l], inter * n_exp, hidden, s + 6));
        try addT(&tensors, alloc, try std.fmt.bufPrint(&nbuf, "blk.{d}.ffn_down_exps.weight", .{l}), &.{ inter, hidden, n_exp }, down_exp_kinds[l].toGgufType(), try makeQuantPayload(alloc, down_exp_kinds[l], hidden * n_exp, inter, s + 7));
    }

    const gguf_bytes = try buildSynthGgufBytes(alloc, "mistral3", n_layers, hidden, inter, n_exp, vocab, tensors.items);
    defer alloc.free(gguf_bytes);

    try tmp.dir.writeFile(io, .{ .sub_path = "ud_mix.gguf", .data = gguf_bytes });
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(tmp_abs);
    const gguf_path = try std.fmt.allocPrint(alloc, "{s}/ud_mix.gguf", .{tmp_abs});
    defer alloc.free(gguf_path);
    const pack_path = try std.fmt.allocPrint(alloc, "{s}/ud_mix.hix2pack", .{tmp_abs});
    defer alloc.free(pack_path);

    const detected = try detectGgufArchitecture(alloc, gguf_path);
    defer alloc.free(detected);
    try t.expectEqualStrings("mistral3", detected);
    const spec = findSpecForArch(detected).?;

    var gd = try GgufDir.open(alloc, gguf_path);
    defer gd.deinit();

    var plan = try planCheckpoint(alloc, &gd, spec);
    defer plan.deinit(alloc);
    try t.expectEqual(@as(u32, 3), plan.num_layers);
    try t.expect(plan.distinctQuantCount() >= 12);

    const hdr = try packFromSpec(alloc, &gd, spec, pack_path);
    try t.expectEqual(@as(u32, 3), hdr.meta.num_layers);
    try t.expect((hdr.meta.flags & hix2pack.PACK_FLAG_GGML) != 0);

    // Synthesized config.json must round-trip through model_config.parseConfigJson!
    const synth_cfg = try synthesizeConfigJson(alloc, &gd, spec);
    defer alloc.free(synth_cfg);
    const parsed_mc = try model_config.parseConfigJson(alloc, synth_cfg);
    try t.expectEqual(model_config.ModelArch.mistral5, parsed_mc.arch);
    try t.expectEqual(@as(u32, 3), parsed_mc.num_hidden_layers);

    // Re-open packed .hix2pack and verify per-layer mixed GGML descriptors!
    var pf = try hix2pack.Hix2PackStream.open(alloc, pack_path, false, true);
    defer pf.deinit();

    // Layer 0 w13: homogeneous IQ2_XXS
    const l0_w13 = try pf.readVerifiedEntryAlloc(alloc, "L0.moe.w13.ggmlblob");
    defer alloc.free(l0_w13);
    var d0: [2]abi.Hix2GgmlDesc = undefined;
    _ = try ggml_quant.fillGgmlDescsFromBlob(l0_w13, 0, &d0);
    try t.expectEqual(@intFromEnum(ggml_quant.GgmlKind.iq2_xxs), d0[0].kind);
    try t.expectEqual(@as(u32, 2 * inter), d0[0].r_total);

    // Layer 1 w13: heterogeneous Q2_K + Q3_K fused cleanly to Q8_0
    const l1_w13 = try pf.readVerifiedEntryAlloc(alloc, "L1.moe.w13.ggmlblob");
    defer alloc.free(l1_w13);
    var d1: [2]abi.Hix2GgmlDesc = undefined;
    _ = try ggml_quant.fillGgmlDescsFromBlob(l1_w13, 0, &d1);
    try t.expectEqual(@intFromEnum(ggml_quant.GgmlKind.q8_0), d1[0].kind);

    // Layer 1 down_exps: MXFP4 preserved natively
    const l1_w2 = try pf.readVerifiedEntryAlloc(alloc, "L1.moe.w2.ggmlblob");
    defer alloc.free(l1_w2);
    var d1_w2: [2]abi.Hix2GgmlDesc = undefined;
    _ = try ggml_quant.fillGgmlDescsFromBlob(l1_w2, 0, &d1_w2);
    try t.expectEqual(@intFromEnum(ggml_quant.GgmlKind.mxfp4), d1_w2[0].kind);

    // Layer 2 w13: homogeneous IQ3_S preserved natively
    const l2_w13 = try pf.readVerifiedEntryAlloc(alloc, "L2.moe.w13.ggmlblob");
    defer alloc.free(l2_w13);
    var d2: [2]abi.Hix2GgmlDesc = undefined;
    _ = try ggml_quant.fillGgmlDescsFromBlob(l2_w13, 0, &d2);
    try t.expectEqual(@intFromEnum(ggml_quant.GgmlKind.iq3_s), d2[0].kind);
}
