// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Direct `SafetensorsDir` loader and VRAM sizing for `Mistral-5-Nano`
//! (`Mistral5ForCausalLM`) **HI2 v7.0 (`HI2BLOB7`)** checkpoints produced by
//! `hi2-zig qad-mistral5-v7` (e.g. `BlivionIaG/Mistral-5-Nano-95B-A7B-HI2-v7-3.75bpw`).
//!
//! Layout contract:
//!   - `config.json` with `arch == .mistral5` and `quant_format == .hi2_v7_0`
//!   - `preserved.safetensors`: byte-exact `tok_embeddings.weight`, static norms,
//!     wide-residual connection logits, GDP conv/decay/gates, DSA indexer norms,
//!     router gates/biases (plus preserved `vision_*` and `mtp_layers.0.*` tensors)
//!   - `layer_{b:02}.safetensors`: `<base>.hi2v7blob` (`num_slices == 1`, zero `cid=2`,
//!     `rot_in=128`, `rot_out=1`, `k_out=4` on non-`plain8` routed `w1`, `k_out=0` elsewhere)
//!     and optional `<base>.hi2v7_scale_mult` (`F32 [rows]`)
//!   - `head.safetensors`: `output.hi2v7blob` (`plain8`, `cid=23`)

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const st = @import("../../loader/safetensors.zig");
const st_dir_mod = @import("../../loader/safetensors_dir.zig");
const SafetensorsDir = st_dir_mod.SafetensorsDir;
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const qwen4_v7_moe_abi = @import("../qwen4/qwen4_hi2v7_moe_abi.zig");
const cfgm = @import("config.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");

const Arena = arena_mod.VramArena;
pub const FORBIDDEN_CID2: u8 = 2;

/// Returns true when `dir_path` is a HuggingFace-style `Mistral-5-Nano`
/// HI2 v7.0 (`HI2BLOB7`) safetensors directory.
pub fn isHi2V7Dir(io: std.Io, dir_path: []const u8) bool {
    const mc_opt = model_config.loadFromDir(std.heap.page_allocator, io, dir_path) catch return false;
    const mc = mc_opt orelse return false;
    if (mc.arch != .mistral5 or !mc.quant_format.isHi2V7()) return false;
    const trimmed = std.mem.trimEnd(u8, dir_path, "/");
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const idx_p = std.fmt.bufPrint(&pbuf, "{s}/model.safetensors.index.json", .{trimmed}) catch return false;
    const f = (if (std.fs.path.isAbsolute(idx_p))
        std.Io.Dir.openFileAbsolute(io, idx_p, .{})
    else
        std.Io.Dir.cwd().openFile(io, idx_p, .{})) catch return false;
    f.close(io);
    return true;
}

pub fn loadDirModelConfig(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !model_config.ModelConfig {
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    if (mc.arch != .mistral5) return error.UnsupportedModelArchitecture;
    if (!mc.quant_format.isHi2V7()) return error.UnsupportedQuantMethod;
    const trimmed = std.mem.trimEnd(u8, dir_path, "/");
    const params_p = try std.fmt.allocPrint(allocator, "{s}/params.json", .{trimmed});
    defer allocator.free(params_p);
    if (try model_config.readSmallFilePosix(allocator, params_p, 1024 * 1024)) |pb| {
        defer allocator.free(pb);
        model_config.applyParamsJson(&mc, allocator, pb);
    }
    return mc;
}

/// Validates and parses header metadata for `blob_bytes`, hard-rejecting `cid=2`.
pub fn validateMistral5Hi2V7BlobHeader(blob_bytes: []const u8) !hi2_v7.Hi2V7BlobHeader {
    if (blob_bytes.len < @sizeOf(hi2_v7.Hi2V7BlobHeader)) return error.InvalidHi2V7Blob;
    const hdr = std.mem.bytesToValue(hi2_v7.Hi2V7BlobHeader, blob_bytes[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)]);
    if (!std.mem.eql(u8, &hdr.magic, &hi2_v7.HI2_V7_BLOB_MAGIC)) return error.InvalidHi2V7Magic;
    if (hdr.num_slices != 1) return error.UnsupportedHi2V7Slices;
    if (hdr.uniform_cid == FORBIDDEN_CID2) return error.ForbiddenCid2;
    if (!hi2_v7_loader.isGpuDirectCodec(hdr.uniform_cid)) return error.UnsupportedHi2V7Codec;
    return hdr;
}

fn uploadSlice(device: hal.DeviceHAL, arena: *Arena, data: []const u8, alignment: usize) !u64 {
    return (try arena.allocUpload(device, data, alignment)).va;
}

fn loadConvertedFull(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    dir: *SafetensorsDir,
    name: []const u8,
    want_dtype: st.DType,
) !u64 {
    const res = try st_dir_mod.getTensorReq(dir, name);
    const bytes = try st_dir_mod.tensorBytesConverted(allocator, res, want_dtype);
    defer allocator.free(bytes);
    return try uploadSlice(device, arena, bytes, 64);
}

fn loadF16MatRowSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    dir: *SafetensorsDir,
    name: []const u8,
    glob_rows: usize,
    expect_cols: usize,
    row_lo: usize,
    row_count: usize,
) !types.F16Mat {
    const res = try st_dir_mod.getTensorReq(dir, name);
    const sh = res.meta.shapeSlice();
    if (sh.len != 2 or sh[0] != glob_rows or sh[1] != expect_cols) return error.ShapeMismatch;
    const bytes = try st_dir_mod.tensorBytesConverted(allocator, res, .f16);
    defer allocator.free(bytes);
    const row_bytes = expect_cols * 2;
    const off = row_lo * row_bytes;
    const len = row_count * row_bytes;
    if (off + len > bytes.len) return error.ShapeMismatch;
    return .{
        .va = try uploadSlice(device, arena, bytes[off..][0..len], 64),
        .rows = @intCast(row_count),
        .cols = @intCast(expect_cols),
    };
}

fn loadConvertedRowSlice(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    dir: *SafetensorsDir,
    name: []const u8,
    want_dtype: st.DType,
    row_lo: usize,
    row_count: usize,
    row_cols: usize,
) !u64 {
    const res = try st_dir_mod.getTensorReq(dir, name);
    const bytes = try st_dir_mod.tensorBytesConverted(allocator, res, want_dtype);
    defer allocator.free(bytes);
    const elem_b: usize = switch (want_dtype) {
        .f16, .bf16 => 2,
        .f32 => 4,
        else => return error.UnsupportedDType,
    };
    const row_bytes = row_cols * elem_b;
    const off = row_lo * row_bytes;
    const len = row_count * row_bytes;
    if (off + len > bytes.len) return error.ShapeMismatch;
    return try uploadSlice(device, arena, bytes[off..][0..len], 64);
}

fn loadScaleMultOpt(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    base: []const u8,
    row_lo: u32,
    row_count: u32,
    glob_rows: u32,
) !?[]f32 {
    var nbuf: [320]u8 = undefined;
    const sm_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_scale_mult", .{base});
    const res = (try dir.getTensor(sm_name)) orelse return null;
    if (res.meta.dtype != .f32) return error.UnsupportedDType;
    if (res.meta.numel() != glob_rows) return error.ShapeMismatch;
    const out = try allocator.alloc(f32, row_count);
    errdefer allocator.free(out);
    const off: usize = @as(usize, row_lo) * @sizeOf(f32);
    const len: usize = @as(usize, row_count) * @sizeOf(f32);
    @memcpy(std.mem.sliceAsBytes(out), res.bytes[off..][0..len]);
    return out;
}

/// Uploads a single `<base>.hi2v7blob` (plus optional `<base>.hi2v7_scale_mult`)
/// with optional row-sharding or K-sharding for `TP=1/2/4`.
/// Hard-rejects `cid=2`.
pub fn uploadHi2V7BlobSharded(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *Arena,
    dir: *SafetensorsDir,
    base: []const u8,
    glob_rows: u32,
    glob_cols: u32,
    row_lo: u32,
    row_count: u32,
    col_lo: u32,
    col_count: u32,
) !hi2_v7_loader.Hi2V7Mat {
    var nbuf: [320]u8 = undefined;
    const blob_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{base});
    const res = try st_dir_mod.getTensorReq(dir, blob_name);
    if (res.meta.dtype != .u8) return error.UnsupportedDType;
    const aligned_src: ?[]align(64) u8 = if ((@intFromPtr(res.bytes.ptr) & 7) != 0) blk_al: {
        const buf = try allocator.alignedAlloc(u8, .@"64", res.bytes.len);
        @memcpy(buf, res.bytes);
        break :blk_al buf;
    } else null;
    defer if (aligned_src) |b| allocator.free(b);
    const src_bytes: []const u8 = if (aligned_src) |b| b else res.bytes;

    const hdr = try validateMistral5Hi2V7BlobHeader(src_bytes);
    if (hdr.r_slice != glob_rows or hdr.k_pad != glob_cols) return error.ShapeMismatch;

    const is_row_shard = (row_lo != 0 or row_count != glob_rows);
    const is_col_shard = (col_lo != 0 or col_count != glob_cols);
    if (is_row_shard and is_col_shard) return error.UnsupportedTpSharding;

    const sliced_owned: ?[]align(64) u8 = if (is_row_shard)
        try hi2_v7.sliceHi2V7BlobRowSharded(allocator, src_bytes, row_lo, row_count)
    else if (is_col_shard)
        try hi2_v7.sliceHi2V7BlobKShardPadded(allocator, src_bytes, col_lo, col_count)
    else
        null;
    defer if (sliced_owned) |b| allocator.free(b);
    const upload_bytes: []const u8 = if (sliced_owned) |b| b else src_bytes;

    const sm_opt = try loadScaleMultOpt(allocator, dir, base, row_lo, row_count, glob_rows);
    defer if (sm_opt) |sm| allocator.free(sm);

    var mat = try hi2_v7_loader.uploadHi2V7BlobEx(
        device,
        arena,
        upload_bytes,
        .{ .qad_scale_mult = sm_opt },
        row_count,
        col_count,
        false,
    );
    mat.col_off = col_lo;
    mat.row_off = row_lo;
    return mat;
}

fn isBlobForMoe(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".experts.") != null;
}

fn isGdpLayerTensor(blocks_meta: []const cfgm.LayerBlock, name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "layers.")) return false;
    const rest = name["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const src_l = std.fmt.parseInt(u32, rest[0..dot], 10) catch return false;
    for (blocks_meta) |bm| {
        if (bm.src_layer_index == src_l and bm.attn_kind == .gdp) return true;
    }
    return false;
}

fn isShardedForTp(blocks_meta: []const cfgm.LayerBlock, name: []const u8) bool {
    if ((std.mem.indexOf(u8, name, ".attention.wk.") != null or
        std.mem.indexOf(u8, name, ".attention.wv.") != null) and
        isGdpLayerTensor(blocks_meta, name))
    {
        return true;
    }
    return std.mem.startsWith(u8, name, "output.") or
        std.mem.startsWith(u8, name, "tok_embeddings.") or
        std.mem.indexOf(u8, name, ".experts.") != null or
        std.mem.indexOf(u8, name, ".ffn.ffn.") != null or
        std.mem.indexOf(u8, name, ".shared_experts.") != null or
        std.mem.indexOf(u8, name, ".attention.wq.") != null or
        std.mem.indexOf(u8, name, ".attention.wo.") != null or
        std.mem.indexOf(u8, name, ".attention.wo_gate.") != null or
        std.mem.indexOf(u8, name, ".attention.w_decay.") != null or
        std.mem.indexOf(u8, name, ".attention.w_beta.") != null or
        std.mem.indexOf(u8, name, ".attention.q_conv1d.") != null or
        std.mem.indexOf(u8, name, ".attention.k_conv1d.") != null or
        std.mem.indexOf(u8, name, ".attention.v_conv1d.") != null or
        std.mem.indexOf(u8, name, ".attention.decay.") != null or
        std.mem.indexOf(u8, name, ".attention.o_norm.") != null;
}

/// Header-only VRAM sizing for a `Mistral-5-Nano` HI2 v7.0 (`HI2BLOB7`) directory.
pub fn readHi2V7VramInfo(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    tp_world: u32,
) !weights.PackVramInfo {
    const mc = try loadDirModelConfig(allocator, io, dir_path);
    const blocks_meta = try cfgm.parsePattern(allocator, mc.hybridLayerPatternSlice());
    defer allocator.free(blocks_meta);

    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    for (blocks_meta) |bm| {
        if (bm.attn_kind == .gdp) n_gdp += 1;
        if (bm.attn_kind == .dsa) n_dsa += 1;
        if (bm.ffn_kind == .shortcut_moe) n_moe += 1;
    }

    var dir = try SafetensorsDir.open(allocator, dir_path);
    defer dir.deinit();

    var non_moe_bytes: u64 = 0;
    var moe_bytes: u64 = 0;
    var max_moe_page: u64 = 0;
    var vis_bytes: u64 = 0;
    var mtp_bytes: u64 = 0;

    var it = dir.key_to_shard.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        var loc = (try dir.getTensorLocation(allocator, name)) orelse continue;
        defer loc.deinit(allocator);
        const raw_b: u64 = loc.byte_len;
        if (std.mem.startsWith(u8, name, "vision_encoder.") or
            std.mem.startsWith(u8, name, "patch_merger.") or
            std.mem.startsWith(u8, name, "pre_mm_projector_norm."))
        {
            vis_bytes += raw_b;
            continue;
        }
        if (std.mem.startsWith(u8, name, "mtp_layers.") or
            std.mem.startsWith(u8, name, "mtp_linear.") or
            std.mem.startsWith(u8, name, "mtp_norm"))
        {
            mtp_bytes += raw_b;
            continue;
        }
        const sh_b: u64 = if (isShardedForTp(blocks_meta, name))
            std.mem.alignForward(u64, (raw_b + tp_world - 1) / tp_world, 256)
        else
            std.mem.alignForward(u64, raw_b, 256);

        if (isBlobForMoe(name)) {
            moe_bytes += sh_b;
            if (sh_b > max_moe_page) max_moe_page = sh_b;
        } else {
            non_moe_bytes += sh_b;
        }
    }

    // Reserve descriptor tables + alignment headroom (32 B/expert * 2 tables + 128 B/mat * ~29k mats).
    const desc_headroom: u64 = 64 * 1024 * 1024;
    const total_per_rank = non_moe_bytes + moe_bytes + desc_headroom;
    return .{
        .mc = mc,
        .quant_mode = .hi2_v7,
        .has_mtp = false, // mtp_layers.0.* preserved verbatim on disk; runtime companion wiring pending follow-up PR
        .has_vision = false, // vision_encoder.* preserved verbatim on disk; runtime companion wiring pending follow-up PR
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .n_moe = n_moe,
        .n_blocks = @intCast(blocks_meta.len),
        .weights_bytes_per_rank = total_per_rank,
        .non_moe_weights_bytes_per_rank = non_moe_bytes + desc_headroom,
        .moe_experts_bytes_per_rank = moe_bytes,
        .max_moe_page_bytes = max_moe_page,
        .mtp_weights_bytes_per_rank = 0,
        .vis_weights_bytes = 0,
    };
}

/// Loads all text + `lm_head` + routed MoE `HI2BLOB7` tensors from `dir_path`
/// directly into `arena` for `TP=1/2/4` HIP execution.
pub fn loadWeightsFromHi2V7Dir(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    arena: *Arena,
    dir_path: []const u8,
    mc_in: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !types.Weights {
    const mc = mc_in.*;
    const sp = try weights.Mistral5ShardPlan.init(&mc, tp_world, tp_rank);
    const blocks_meta = try cfgm.parsePattern(allocator, mc.hybridLayerPatternSlice());
    errdefer allocator.free(blocks_meta);
    const blocks = try allocator.alloc(types.BlockWeights, blocks_meta.len);
    errdefer allocator.free(blocks);

    var dir = try SafetensorsDir.open(allocator, dir_path);
    defer dir.deinit();
    _ = io;

    var n_gdp: u32 = 0;
    var n_dsa: u32 = 0;
    var n_moe: u32 = 0;
    for (blocks_meta) |bm| {
        if (bm.attn_kind == .gdp) n_gdp += 1;
        if (bm.attn_kind == .dsa) n_dsa += 1;
        if (bm.ffn_kind == .shortcut_moe) n_moe += 1;
    }

    const H: u32 = mc.hidden_size;
    const V: u32 = mc.vocab_size;
    const emb_mat = try loadF16MatRowSharded(allocator, device, arena, &dir, "tok_embeddings.weight", V, H, sp.vocab.off, sp.vocab.len);
    const wide_readout_logit_va = try loadConvertedFull(allocator, device, arena, &dir, "wide_residual_readout.read_logit", .f32);
    const final_norm_va = try loadConvertedFull(allocator, device, arena, &dir, "norm.weight", .f16);
    const out_v7 = try uploadHi2V7BlobSharded(
        allocator,
        device,
        arena,
        &dir,
        "output",
        V,
        H,
        sp.vocab.off,
        sp.vocab.len,
        0,
        H,
    );

    const n_exp: usize = mc.n_routed_experts;
    const e_hid: u32 = mc.intermediate_size;
    const lat_d: u32 = mc.moe_latent_dim;
    var nb: [256]u8 = undefined;
    var blocks_inited: usize = 0;
    errdefer {
        for (blocks[0..blocks_inited]) |*bw| {
            if (bw.moe) |*m| switch (m.experts) {
                .hi2v7 => |eb| {
                    allocator.free(eb.w1_mats);
                    allocator.free(eb.w2_mats);
                },
                else => {},
            };
        }
    }

    for (blocks_meta, 0..) |bm, bi| {
        const L = bm.src_layer_index;
        var bw = types.BlockWeights{
            .block_index = bm.block_index,
            .src_layer_index = L,
            .attn_kind = bm.attn_kind,
            .ffn_kind = bm.ffn_kind,
            .gdp_idx = bm.gdp_idx,
            .dsa_idx = bm.dsa_idx,
            .moe_idx = bm.moe_idx,
        };

        switch (bm.attn_kind) {
            .gdp => {
                const n_h: u32 = mc.gdp_n_v_heads;
                const h_loc: u32 = sp.gdp_v_heads.len;
                const h_off: u32 = sp.gdp_v_heads.off;
                const dqk: u32 = mc.gdp_qk_head_dim;
                const dv: u32 = mc.gdp_v_head_dim;
                const nhh: u32 = mc.gdp_num_householder;
                const conv_k: u32 = mc.gdp_conv_kernel_size;
                const q_glob: u32 = n_h * dqk;
                const q_loc: u32 = h_loc * dqk;
                const q_off: u32 = h_off * dqk;
                const k_glob: u32 = n_h * nhh * dqk;
                const k_loc: u32 = h_loc * nhh * dqk;
                const k_off: u32 = h_off * nhh * dqk;
                const v_glob: u32 = n_h * nhh * dv;
                const v_loc: u32 = h_loc * nhh * dv;
                const v_off: u32 = h_off * nhh * dv;
                const vo_glob: u32 = n_h * dv;
                const vo_loc: u32 = h_loc * dv;
                const vo_off: u32 = h_off * dv;
                const wq = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wq", .{L}), q_glob, H, q_off, q_loc, 0, H);
                const wk = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wk", .{L}), k_glob, H, k_off, k_loc, 0, H);
                const wv = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wv", .{L}), v_glob, H, v_off, v_loc, 0, H);
                const wo_g = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo_gate", .{L}), vo_glob, H, vo_off, vo_loc, 0, H);
                const wo = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo", .{L}), H, vo_glob, 0, H, vo_off, vo_loc);
                const w_decay = try loadF16MatRowSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.w_decay.weight", .{L}), n_h, H, h_off, h_loc);
                const w_beta = try loadF16MatRowSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.w_beta.weight", .{L}), n_h * nhh, H, h_off * nhh, h_loc * nhh);
                bw.gdp = .{
                    .attn_norm_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_norm.weight", .{L}), .f16),
                    .conn_read_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_connection.reader.read_logit", .{L}), .f32),
                    .conn_ret_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_connection.writer.discount.retention_logit", .{L}), .f32),
                    .conn_write_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_connection.writer.write_logit", .{L}), .f32),
                    .wq = .{ .hi2v7 = wq },
                    .wk = .{ .hi2v7 = wk },
                    .wv = .{ .hi2v7 = wv },
                    .wo_gate = .{ .hi2v7 = wo_g },
                    .wo = .{ .hi2v7 = wo },
                    .w_decay = w_decay,
                    .w_beta = w_beta,
                    .q_conv1d_va = try loadConvertedRowSlice(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.q_conv1d.weight", .{L}), .f16, q_off, q_loc, conv_k),
                    .k_conv1d_va = try loadConvertedRowSlice(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.k_conv1d.weight", .{L}), .f16, k_off, k_loc, conv_k),
                    .v_conv1d_va = try loadConvertedRowSlice(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.v_conv1d.weight", .{L}), .f16, v_off, v_loc, conv_k),
                    .a_log_va = try loadConvertedRowSlice(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.decay.A_log", .{L}), .f32, h_off, h_loc, 1),
                    .dt_bias_va = try loadConvertedRowSlice(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.decay.dt_bias", .{L}), .f32, h_off, h_loc, 1),
                    .o_norm_va = try loadConvertedRowSlice(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.o_norm.weight", .{L}), .f16, vo_off, vo_loc, 1),
                    .n_heads_local = h_loc,
                    .wo_col_off = vo_off,
                };
            },
            .dsa => {
                const hd: u32 = mc.head_dim;
                const q_glob: u32 = mc.num_attention_heads * hd;
                const q_loc: u32 = sp.dsa_q_heads.len * hd;
                const q_off: u32 = sp.dsa_q_heads.off * hd;
                const kv_dim: u32 = mc.num_key_value_heads * hd;
                const iq_dim: u32 = mc.dsa_n_heads * mc.dsa_head_dim;
                const wq = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wq", .{L}), q_glob, H, q_off, q_loc, 0, H);
                const wk = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wk", .{L}), kv_dim, H, 0, kv_dim, 0, H);
                const wv = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wv", .{L}), kv_dim, H, 0, kv_dim, 0, H);
                const wo = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.wo", .{L}), H, q_glob, 0, H, q_off, q_loc);
                const iwq = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.wq_b", .{L}), iq_dim, H, 0, iq_dim, 0, H);
                const iwk = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.wk", .{L}), mc.dsa_head_dim, H, 0, mc.dsa_head_dim, 0, H);
                bw.dsa = .{
                    .attn_norm_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_norm.weight", .{L}), .f16),
                    .conn_read_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_connection.reader.read_logit", .{L}), .f32),
                    .conn_ret_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_connection.writer.discount.retention_logit", .{L}), .f32),
                    .conn_write_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention_connection.writer.write_logit", .{L}), .f32),
                    .wq = .{ .hi2v7 = wq },
                    .wk = .{ .hi2v7 = wk },
                    .wv = .{ .hi2v7 = wv },
                    .wo = .{ .hi2v7 = wo },
                    .idx_wq_b = .{ .hi2v7 = iwq },
                    .idx_wk = .{ .hi2v7 = iwk },
                    .idx_q_norm_w_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.q_input_norm.weight", .{L}), .f16),
                    .idx_q_norm_b_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.q_input_norm.bias", .{L}), .f16),
                    .idx_k_norm_w_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.k_norm.weight", .{L}), .f16),
                    .idx_k_norm_b_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.k_norm.bias", .{L}), .f16),
                    .idx_weights_proj = try loadF16MatRowSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.attention.indexer.weights_proj.weight", .{L}), mc.dsa_n_heads, H, 0, mc.dsa_n_heads),
                    .n_q_local = sp.dsa_q_heads.len,
                    .wo_col_off = q_off,
                };
            },
            .none => {},
        }

        switch (bm.ffn_kind) {
            .dense => {
                const d_glob: u32 = mc.d_rel;
                const d_loc: u32 = sp.dense_inter.len;
                const d_off: u32 = sp.dense_inter.off;
                const w1 = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.ffn.w1", .{L}), d_glob, H, d_off, d_loc, 0, H);
                const w2 = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn.ffn.w2", .{L}), H, d_glob, 0, H, d_off, d_loc);
                bw.dense = .{
                    .ffn_norm_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{L}), .f16),
                    .conn_read_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_connection.reader.read_logit", .{L}), .f32),
                    .conn_ret_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{L}), .f32),
                    .conn_write_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_connection.writer.write_logit", .{L}), .f32),
                    .w1 = .{ .hi2v7 = w1 },
                    .w2 = .{ .hi2v7 = w2 },
                    .inter_local = d_loc,
                    .w2_col_off = d_off,
                };
            },
            .shortcut_moe => {
                const sh_glob: u32 = mc.shared_expert_intermediate_size;
                const sh_loc: u32 = sp.shared_inter.len;
                const sh_off: u32 = sp.shared_inter.off;
                const sw1 = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.shared_experts.w1", .{L}), sh_glob, H, sh_off, sh_loc, 0, H);
                const sw2 = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.shared_experts.w2", .{L}), H, sh_glob, 0, H, sh_off, sh_loc);
                const rd = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.routed_expert_down_proj", .{L}), lat_d, H, 0, lat_d, 0, H);
                const ru = try uploadHi2V7BlobSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.routed_expert_up_proj", .{L}), H, lat_d, 0, H, 0, lat_d);

                const w1_mats = try allocator.alloc(hi2_v7_loader.Hi2V7Mat, n_exp);
                errdefer allocator.free(w1_mats);
                const w2_mats = try allocator.alloc(hi2_v7_loader.Hi2V7Mat, n_exp);
                errdefer allocator.free(w2_mats);
                const w1_tbl = try allocator.alloc(qwen4_v7_moe_abi.Hix2Hi2V7MoeExpertEntry, n_exp);
                defer allocator.free(w1_tbl);
                const w2_tbl = try allocator.alloc(qwen4_v7_moe_abi.Hix2Hi2V7MoeExpertEntry, n_exp);
                defer allocator.free(w2_tbl);

                const eh_loc: u32 = sp.moe_inter.len;
                const eh_off: u32 = sp.moe_inter.off;
                var has_w1_out = false;
                for (0..n_exp) |e| {
                    const m1 = try uploadHi2V7BlobSharded(
                        allocator,
                        device,
                        arena,
                        &dir,
                        try std.fmt.bufPrint(&nb, "layers.{d}.experts.{d}.w1", .{ L, e }),
                        e_hid,
                        lat_d,
                        eh_off,
                        eh_loc,
                        0,
                        lat_d,
                    );
                    if (m1.k_out > 0) has_w1_out = true;
                    w1_mats[e] = m1;
                    w1_tbl[e] = .{
                        .desc_va = m1.desc_va,
                        .inv_col_scale_va = m1.inv_col_scale_va,
                        .post_unrot_scale_va = m1.post_unrot_scale_va,
                        .pad0 = m1.col_off,
                    };

                    const m2 = try uploadHi2V7BlobSharded(
                        allocator,
                        device,
                        arena,
                        &dir,
                        try std.fmt.bufPrint(&nb, "layers.{d}.experts.{d}.w2", .{ L, e }),
                        lat_d,
                        e_hid,
                        0,
                        lat_d,
                        eh_off,
                        eh_loc,
                    );
                    w2_mats[e] = m2;
                    w2_tbl[e] = .{
                        .desc_va = m2.desc_va,
                        .inv_col_scale_va = m2.inv_col_scale_va,
                        .post_unrot_scale_va = m2.post_unrot_scale_va,
                        .pad0 = m2.col_off,
                    };
                }
                const w1_tbl_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(w1_tbl), 64);
                const w2_tbl_va = try uploadSlice(device, arena, std.mem.sliceAsBytes(w2_tbl), 64);

                bw.moe = .{
                    .ffn_norm_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_norm.weight", .{L}), .f16),
                    .conn_read_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_connection.reader.read_logit", .{L}), .f32),
                    .conn_ret_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{L}), .f32),
                    .conn_write_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.ffn_connection.writer.write_logit", .{L}), .f32),
                    .shortcut_read_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.shortcut_moe_reader.read_logit", .{L}), .f32),
                    .shortcut_norm_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.shortcut_moe_pre_norm.weight", .{L}), .f16),
                    .gate = try loadF16MatRowSharded(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.gate.weight", .{L}), n_exp, H, 0, n_exp),
                    .router_biases_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.router_biases", .{L}), .f32),
                    .shared_w1 = .{ .hi2v7 = sw1 },
                    .shared_w2 = .{ .hi2v7 = sw2 },
                    .routed_down = .{ .hi2v7 = rd },
                    .routed_norm_va = try loadConvertedFull(allocator, device, arena, &dir, try std.fmt.bufPrint(&nb, "layers.{d}.routed_expert_norm.weight", .{L}), .f16),
                    .routed_up = .{ .hi2v7 = ru },
                    .experts = .{ .hi2v7 = .{
                        .w1_tbl_va = w1_tbl_va,
                        .w2_tbl_va = w2_tbl_va,
                        .w1_mats = w1_mats,
                        .w2_mats = w2_mats,
                        .n_experts = @intCast(n_exp),
                        .w1_rows_local = eh_loc,
                        .w1_cols = lat_d,
                        .w2_rows = lat_d,
                        .w2_cols_local = eh_loc,
                        .w2_col_off = eh_off,
                        .has_w1_outliers = has_w1_out,
                    } },
                    .shared_inter_local = sh_loc,
                    .shared_w2_col_off = sh_off,
                };
            },
            .none => {},
        }

        blocks[bi] = bw;
        blocks_inited += 1;
    }

    return .{
        .mc = mc,
        .quant_mode = .hi2_v7,
        .blocks_meta = blocks_meta,
        .blocks = blocks,
        .tok_embeddings = emb_mat,
        .wide_readout_logit_va = wide_readout_logit_va,
        .final_norm_va = final_norm_va,
        .output_hi2v7 = out_v7,
        .vocab_start = sp.vocab.off,
        .vocab_local = sp.vocab.len,
        .n_gdp = n_gdp,
        .n_dsa = n_dsa,
        .n_moe = n_moe,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .hi2_col_seed = mc.hi2_col_seed,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "mistral5 hi2_v7_loader rejects forbidden cid=2 and verifies TP sharding rules" {
    var hdr = hi2_v7.Hi2V7BlobHeader{
        .num_slices = 1,
        .r_slice = 16,
        .k_pad = 128,
        .n_words = 20,
        .flags = 0,
        .uniform_cid = FORBIDDEN_CID2,
        .tile_order = 0,
        .k_out = 0,
        .rot_in = 128,
        .rot_out = 1,
        .blk_k = 0,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
        .codes_off = @sizeOf(hi2_v7.Hi2V7BlobHeader),
        .row_scale_off = @sizeOf(hi2_v7.Hi2V7BlobHeader) + 256,
        .exp_u4_off = 0,
        .out_idx_off = 0,
        .out_w_off = 0,
        .out_scale_off = 0,
        .cb3_words_off = 0,
        .w4nl_lut_off = 0,
        .total_words = 160,
    };
    try std.testing.expectError(error.ForbiddenCid2, validateMistral5Hi2V7BlobHeader(std.mem.asBytes(&hdr)));

    // Verify all Mistral-5-Nano K-sharded dims align to rot_in=128 across TP=1/2/4.
    inline for (.{ 1, 2, 4 }) |tp| {
        try std.testing.expectEqual(@as(u32, 0), ((24 * 64) / tp) % 128); // GDP wo
        try std.testing.expectEqual(@as(u32, 0), ((16 * 256) / tp) % 128); // DSA wo
        try std.testing.expectEqual(@as(u32, 0), (12_288 / tp) % 128); // dense w2
        try std.testing.expectEqual(@as(u32, 0), (4096 / tp) % 128); // shared/expert w2
    }

    const bm_test = [_]cfgm.LayerBlock{
        .{ .block_index = 0, .src_layer_index = 0, .attn_kind = .gdp, .ffn_kind = .none, .gdp_idx = 0, .dsa_idx = 0, .moe_idx = 0 },
        .{ .block_index = 1, .src_layer_index = 5, .attn_kind = .dsa, .ffn_kind = .shortcut_moe, .gdp_idx = 0, .dsa_idx = 0, .moe_idx = 0 },
    };
    try std.testing.expect(isShardedForTp(&bm_test, "output.hi2v7blob"));
    try std.testing.expect(isShardedForTp(&bm_test, "layers.0.attention.wk.hi2v7blob"));
    try std.testing.expect(isShardedForTp(&bm_test, "layers.0.attention.wv.hi2v7blob"));
    try std.testing.expect(!isShardedForTp(&bm_test, "layers.5.attention.wk.hi2v7blob"));
    try std.testing.expect(!isShardedForTp(&bm_test, "layers.5.attention.wv.hi2v7blob"));
    try std.testing.expect(isShardedForTp(&bm_test, "layers.12.experts.0.w1.hi2v7blob"));
    try std.testing.expect(isBlobForMoe("layers.12.experts.0.w1.hi2v7blob"));
    try std.testing.expect(!isBlobForMoe("layers.12.shared_experts.w1.hi2v7blob"));
    try std.testing.expect(!isShardedForTp(&bm_test, "layers.12.routed_expert_down_proj.hi2v7blob"));
}
