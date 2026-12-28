// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native `HI2 v7.0` (`HI2BLOB7`) detection, packing, and dispatch helpers for
//! `Inkling-2-Mini` (`thinkingmachines/Inkling-2-Mini` / `qad_inkling2_run_v1`).
//!
//! Reuses shared `HI2BLOB7` helpers without duplicating codec logic:
//! - `src/model/qwen4/hi2_v7_pack.zig` (`repackHi2V7ExpertFieldsToBlob`, `inferHi2V7CidFromNWords`)
//! - `src/quant/hi2_v7_loader.zig` (`Hi2V7Kernels`, `Hi2V7Mat`, `loadHi2V7FromPack`,
//!   `launchFwhtQuantI8`, `launchMatmulWithScratch`)
//! - `src/model/inkling2/pack.zig` (canonical key mapping + vision/MTP flags)
//!
//! Keeps legacy `HI2BLOB1` (`HI2 v4.1`) intact alongside `HI2BLOB7` until the
//! production M5 Ultra `HI2 v7` checkpoint is qualified end to end.

const std = @import("std");
const util = @import("util");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const st = @import("../../loader/safetensors.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const qwen4_v7_pack = @import("../qwen4/hi2_v7_pack.zig");
const model_pack = @import("../pack.zig");

pub const QAD_INKLING2_SCHEMA: []const u8 = "qad_inkling2_run_v1";

pub const Inkling2ExpertFormat = enum {
    hi2blob1_legacy,
    hi2blob7_v7,
};

/// Returns true when the packed `.hix2pack` contains native `HI2BLOB7` routed experts.
pub fn hasHi2V7Experts(stream: *const hix2pack.Hix2PackStream) bool {
    return (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V7) != 0 or
        stream.getEntry("L0.moe.e0.w13.hi2v7blob") != null;
}

/// Selects the active routed-expert runtime backend from a `.hix2pack` stream.
/// Prefers native `HI2BLOB7` whenever present; falls back cleanly to legacy
/// `HI2BLOB1` so existing checkpoints keep serving until retired.
pub fn detectExpertFormat(stream: *const hix2pack.Hix2PackStream) Inkling2ExpertFormat {
    return if (hasHi2V7Experts(stream)) .hi2blob7_v7 else .hi2blob1_legacy;
}

fn readFileAllocPath(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const pz = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, path);
    const fd = try util.common.openFd(pz.ptr, .read, 0);
    defer util.common.closeFd(fd);
    const fsize = try util.common.lseekEnd(fd);
    if (fsize > max_bytes) return error.FileTooBig;
    const buf = try allocator.alloc(u8, @intCast(fsize));
    errdefer allocator.free(buf);
    if (fsize > 0) try util.common.preadExactFd(fd, buf, 0);
    return buf;
}

fn fileExistsPath(allocator: std.mem.Allocator, path: []const u8) bool {
    const pz = allocator.allocSentinel(u8, path.len, 0) catch return false;
    defer allocator.free(pz);
    @memcpy(pz, path);
    const fd = util.common.openFd(pz.ptr, .read, 0) catch return false;
    util.common.closeFd(fd);
    return true;
}

/// Returns true iff `model_dir` is a `qad_inkling2_run_v1` HI2 v7 output directory
/// (either via `qad.json` schema `"qad_inkling2_run_v1"` or via `config.json` with
/// `model_type == "inkling2_loop"` and `quantization_config: {quant_method: "hi2", format_version: "7.0"}`).
pub fn isQadInkling2RunDir(allocator: std.mem.Allocator, model_dir: []const u8) bool {
    const qad_path = std.fmt.allocPrint(allocator, "{s}/qad.json", .{model_dir}) catch return false;
    defer allocator.free(qad_path);
    if (readFileAllocPath(allocator, qad_path, 16 * 1024 * 1024)) |buf| {
        defer allocator.free(buf);
        if (std.json.parseFromSlice(std.json.Value, allocator, buf, .{})) |parsed_val| {
            var parsed = parsed_val;
            defer parsed.deinit();
            if (parsed.value == .object) {
                if (parsed.value.object.get("schema")) |sc| {
                    if (sc == .string and std.mem.eql(u8, sc.string, QAD_INKLING2_SCHEMA)) return true;
                }
            }
        } else |_| {}
    } else |_| {}

    const cfg_path = std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir}) catch return false;
    defer allocator.free(cfg_path);
    const cbuf = readFileAllocPath(allocator, cfg_path, 16 * 1024 * 1024) catch return false;
    defer allocator.free(cbuf);
    const mc = model_config.parseConfigJson(allocator, cbuf) catch return false;
    return mc.arch == .inkling2_loop and mc.quant_format.isHi2V7();
}

/// Dispatches a single native `HI2BLOB7` routed-expert projection (`w13` or `w2`)
/// through the shared `hi2_v7_loader` (`fwht_quant_i8` -> `launchMatmulWithScratch`).
pub fn dispatchExpertProjV7(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: hi2_v7_loader.Hi2V7Kernels,
    mat: hi2_v7_loader.Hi2V7Mat,
    x_raw_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    out_va: u64,
    f32_scratch_va: u64,
    f32_scratch_bytes: usize,
    m_tokens: u32,
    out_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    try hi2_v7_loader.launchFwhtQuantI8(
        device,
        q,
        k,
        x_raw_va,
        mat.inv_col_scale_va,
        x_i8_va,
        x_sc_va,
        m_tokens,
        mat.cols,
        mat.rot_in,
        mat.col_seed,
        opts,
    );
    try hi2_v7_loader.launchMatmulWithScratch(
        device,
        q,
        k,
        mat,
        x_i8_va,
        x_sc_va,
        x_raw_va,
        out_va,
        f32_scratch_va,
        f32_scratch_bytes,
        m_tokens,
        mat.rows,
        mat.cols,
        mat.cols,
        out_f32,
        false,
        use_slc,
        opts,
    );
}

fn measureRepackedExpertBytes(sf: *const st.SafetensorsFile, prefix: []const u8, rows: u32) !u64 {
    var nbuf: [256]u8 = undefined;
    const codes_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingHi2V7Codes;
    var cursor: u64 = @sizeOf(hi2_v7.Hi2V7BlobHeader);
    cursor = std.mem.alignForward(u64, cursor + codes_tm.numel() * 4, 64);
    cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * 4, 64);
    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_exp_u4", .{prefix}))) |etm| {
        if (etm.numel() > 0) cursor = std.mem.alignForward(u64, cursor + etm.numel(), 64);
    }
    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_out_idx", .{prefix}))) |itm| {
        const ko = itm.numel();
        if (ko > 0) {
            cursor = std.mem.alignForward(u64, cursor + ko * 2, 64);
            cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * ko, 64);
            cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * 2, 64);
        }
    }
    return cursor;
}

fn planSidecars(
    allocator: std.mem.Allocator,
    specs: *std.ArrayList(model_pack.PlanSpec),
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
    rows: usize,
    cols: usize,
) !void {
    var sbuf: [320]u8 = undefined;
    const sm_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_scale_mult", .{prefix});
    if (sf.getTensor(sm_name)) |_| {
        try model_pack.pushPlanSpec(allocator, specs, sm_name, .f32, &.{rows});
    }
    const ics_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_inv_col_scale", .{prefix});
    if (sf.getTensor(ics_name)) |_| {
        try model_pack.pushPlanSpec(allocator, specs, ics_name, .f16, &.{cols});
    }
}

fn writeSidecars(
    sw: *hix2pack.PackStreamWriter,
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
) !void {
    var sbuf: [320]u8 = undefined;
    const sm_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_scale_mult", .{prefix});
    if (sf.getTensor(sm_name)) |tm| try sw.writeNextEntry(sm_name, sf.tensorBytes(tm));
    const ics_name = try std.fmt.bufPrint(&sbuf, "{s}.hi2v7_inv_col_scale", .{prefix});
    if (sf.getTensor(ics_name)) |tm| try sw.writeNextEntry(ics_name, sf.tensorBytes(tm));
}

fn companionDstName(kbuf: []u8, key_prefix: []const u8, src_name: []const u8) ![]const u8 {
    if (std.mem.eql(u8, key_prefix, "vis.") and std.mem.startsWith(u8, src_name, "model.visual.")) {
        return try std.fmt.bufPrint(kbuf, "vis.{s}", .{src_name["model.visual.".len..]});
    }
    if (std.mem.startsWith(u8, src_name, key_prefix)) return src_name;
    return try std.fmt.bufPrint(kbuf, "{s}{s}", .{ key_prefix, src_name });
}

fn planCompanionShard(
    allocator: std.mem.Allocator,
    specs: *std.ArrayList(model_pack.PlanSpec),
    sf: *const st.SafetensorsFile,
    key_prefix: []const u8,
) !void {
    var kbuf: [512]u8 = undefined;
    for (sf.tensors) |*tm| {
        const dst_name = try companionDstName(&kbuf, key_prefix, tm.name);
        try model_pack.pushPlanSpec(allocator, specs, dst_name, tm.dtype, tm.shapeSlice());
    }
}

fn writeCompanionShard(
    sw: *hix2pack.PackStreamWriter,
    sf: *const st.SafetensorsFile,
    key_prefix: []const u8,
) !void {
    var kbuf: [512]u8 = undefined;
    for (sf.tensors) |*tm| {
        const dst_name = try companionDstName(&kbuf, key_prefix, tm.name);
        try sw.writeNextEntry(dst_name, sf.tensorBytes(tm));
    }
}

fn convertTensorToF32Local(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]f32 {
    const raw = sf.tensorBytes(tm);
    const n = tm.numel();
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (tm.dtype) {
        .f32 => {
            if (raw.len != n * 4) return error.InvalidHi2V7DType;
            for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        },
        .f16 => {
            if (raw.len != n * 2) return error.InvalidHi2V7DType;
            for (0..n) |i| out[i] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little))));
        },
        .bf16 => {
            if (raw.len != n * 2) return error.InvalidHi2V7DType;
            for (0..n) |i| out[i] = @bitCast(@as(u32, std.mem.readInt(u16, raw[i * 2 ..][0..2], .little)) << 16);
        },
        else => return error.InvalidHi2V7DType,
    }
    return out;
}

fn measurePlain8BlobBytes(rows: u32, cols: u32) u64 {
    const n_rt: u64 = rows / hi2_v7.TILE_H_V7;
    const n_kt: u64 = cols / hi2_v7.TILE_W_V7;
    var cursor: u64 = @sizeOf(hi2_v7.Hi2V7BlobHeader);
    cursor = std.mem.alignForward(u64, cursor + n_rt * n_kt * 64 * 4, 64);
    cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * 4, 64);
    return cursor;
}

/// Validates the safetensors header metadata of a pre-quantized `hi2v7` `plain8`
/// dense or `lm_head` tensor group (`{prefix}.hi2v7_{codes,row_scale,uniform_cid}`).
/// Safe to call on `SafetensorsFile.openHeaderOnly`.
fn validatePreQuantizedPlain8Header(
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
    rows: u32,
    cols: u32,
) !void {
    if ((rows % hi2_v7.TILE_H_V7) != 0 or (cols % 128) != 0) return error.InvalidHi2V7Shape;
    var nbuf: [256]u8 = undefined;

    const codes_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingHi2V7Codes;
    if (codes_tm.dtype != .u32) return error.InvalidHi2V7DType;
    const n_rt: usize = rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = cols / hi2_v7.TILE_W_V7;
    if (codes_tm.numel() != n_rt * n_kt * 64) return error.InvalidHi2V7TileWords;

    const rs_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_row_scale", .{prefix})) orelse return error.MissingHi2V7RowScale;
    switch (rs_tm.dtype) {
        .f32, .f16, .bf16 => {},
        else => return error.InvalidHi2V7DType,
    }
    if (rs_tm.numel() != rows) return error.ShapeMismatch;

    const cid_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_uniform_cid", .{prefix})) orelse return error.MissingHi2V7UniformCid;
    if (cid_tm.dtype != .u8 or cid_tm.numel() != 1) return error.InvalidHi2V7DType;

    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_exp_u4", .{prefix})) != null) return error.InvalidMicroExpShape;
    if (sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_out_idx", .{prefix})) != null) return error.InvalidOutlierStrip;
}

/// Losslessly repacks one pre-quantized `plain8` (`cid = 23`) dense or `lm_head`
/// tensor group (`{prefix}.hi2v7_{codes,row_scale,uniform_cid}`) directly into a
/// canonical 64B-aligned `HI2BLOB7` container without double-quantizing.
pub fn repackHi2V7Plain8FieldsToBlob(
    allocator: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    prefix: []const u8,
    rows: u32,
    cols: u32,
) ![]align(64) u8 {
    try validatePreQuantizedPlain8Header(sf, prefix, rows, cols);
    var nbuf: [256]u8 = undefined;

    const cid_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_uniform_cid", .{prefix})) orelse return error.MissingHi2V7UniformCid;
    const cid_raw = sf.tensorBytes(cid_tm);
    if (cid_raw.len != 1 or cid_raw[0] != 23) return error.InvalidPlain8CodecId;

    const codes_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingHi2V7Codes;
    const codes_raw = sf.tensorBytes(codes_tm);
    const n_words_tot: usize = codes_raw.len / 4;
    const codes = try allocator.alloc(u32, n_words_tot);
    defer allocator.free(codes);
    for (0..n_words_tot) |i| {
        codes[i] = std.mem.readInt(u32, codes_raw[i * 4 ..][0..4], .little);
    }

    const rs_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_row_scale", .{prefix})) orelse return error.MissingHi2V7RowScale;
    const row_scale = try convertTensorToF32Local(allocator, sf, rs_tm);
    defer allocator.free(row_scale);

    return try hi2_v7_loader.buildBlobBytes(allocator, .{
        .rows = rows,
        .cols = cols,
        .uniform_cid = 23, // plain8
        .is_soa = false,
        .outer_svh = false,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
        .codes = codes,
        .row_scale = row_scale,
    });
}

fn inferPlain8DimsFromStatic(sf: *const st.SafetensorsFile, prefix: []const u8) !struct { rows: u32, cols: u32 } {
    var nbuf: [256]u8 = undefined;
    const rs_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_row_scale", .{prefix})) orelse return error.MissingHi2V7RowScale;
    if (rs_tm.shapeSlice().len != 1) return error.InvalidHi2V7Shape;
    const rows_u64: u64 = rs_tm.shapeSlice()[0];
    if (rows_u64 == 0 or (rows_u64 % hi2_v7.TILE_H_V7) != 0) return error.InvalidHi2V7Shape;
    const codes_tm = sf.getTensor(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingHi2V7Codes;
    const n_rt: u64 = rows_u64 / hi2_v7.TILE_H_V7;
    const denom: u64 = n_rt * 64;
    if (denom == 0 or (codes_tm.numel() % denom) != 0) return error.InvalidHi2V7TileWords;
    const n_kt: u64 = codes_tm.numel() / denom;
    const cols_u64: u64 = n_kt * hi2_v7.TILE_W_V7;
    const rows: u32 = @intCast(rows_u64);
    const cols: u32 = @intCast(cols_u64);
    try validatePreQuantizedPlain8Header(sf, prefix, rows, cols);
    return .{ .rows = rows, .cols = cols };
}

fn isPlain8TripletField(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hi2v7_row_scale") or
        std.mem.endsWith(u8, name, ".hi2v7_uniform_cid");
}

/// Atomically packs a `qad_inkling2_run_v1` HI2 v7 checkpoint directory into a
/// canonical 64B-aligned `.hix2pack`, preserving:
/// - Dense text tensors from `static.safetensors`: pre-quantized `hi2v7` `plain8`
///   (`{prefix}.hi2v7_{codes,row_scale,uniform_cid}`) are losslessly repacked into
///   `{prefix}.hi2v7blob` (`HI2BLOB7`, no double-quantizing); legacy BF16/F16/F32
///   tensors are preserved verbatim.
/// - Native `HI2BLOB7` routed experts (`L{l}.moe.e{e}.{w13,w2}.hi2v7blob` + optional sidecars)
/// - Vision tower verbatim from `vision.safetensors` (`vis.*` / `model.visual.*`)
/// - DSpark/MTP weights verbatim from `mtp.safetensors` (`mtp.*`)
/// - `meta.config_json` and optional `meta.generation_config_json`
/// - `PACK_FLAG_HI2_V7` (plus vision bit 0 / MTP bit 1 when present).
pub fn packQadInkling2RunAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const lock = try model_pack.PackLock.acquire(allocator, out_pack_path);
    defer lock.release();

    const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_pack_path);
    defer allocator.free(tmp_path_z);
    errdefer util.common.unlinkZ(tmp_path_z.ptr);

    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    const cfg_json = try readFileAllocPath(allocator, cfg_path, 16 * 1024 * 1024);
    defer allocator.free(cfg_json);
    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_path);
    const gen_json = readFileAllocPath(allocator, gen_path, 4 * 1024 * 1024) catch null;
    defer if (gen_json) |g| allocator.free(g);

    const mc = try model_config.parseConfigJson(allocator, cfg_json);
    const H: usize = @intCast(mc.hidden_size);
    const inter: usize = @intCast(mc.intermediate_size);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const vocab_size: usize = @intCast(mc.vocab_size);

    const static_path = try std.fmt.allocPrint(allocator, "{s}/static.safetensors", .{model_dir});
    defer allocator.free(static_path);
    const has_static = fileExistsPath(allocator, static_path);
    var static_sf: ?st.SafetensorsFile = if (has_static) try st.SafetensorsFile.open(allocator, static_path) else null;
    defer if (static_sf) |*sf| sf.deinit();

    const vis_path = try std.fmt.allocPrint(allocator, "{s}/vision.safetensors", .{model_dir});
    defer allocator.free(vis_path);
    const has_vis = fileExistsPath(allocator, vis_path);
    var vis_sf: ?st.SafetensorsFile = if (has_vis) try st.SafetensorsFile.open(allocator, vis_path) else null;
    defer if (vis_sf) |*sf| sf.deinit();

    const mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{model_dir});
    defer allocator.free(mtp_path);
    const has_mtp = fileExistsPath(allocator, mtp_path);
    var mtp_sf: ?st.SafetensorsFile = if (has_mtp) try st.SafetensorsFile.open(allocator, mtp_path) else null;
    defer if (mtp_sf) |*sf| sf.deinit();

    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(allocator, &specs);

    var nbuf: [256]u8 = undefined;
    var pbuf: [256]u8 = undefined;
    if (static_sf) |*sf| {
        for (sf.tensors) |*tm| {
            if (std.mem.endsWith(u8, tm.name, ".hi2v7_codes")) {
                const prefix = tm.name[0 .. tm.name.len - ".hi2v7_codes".len];
                const dims = try inferPlain8DimsFromStatic(sf, prefix);
                const blob_bytes = measurePlain8BlobBytes(dims.rows, dims.cols);
                try model_pack.pushPlanSpec(allocator, &specs, try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{prefix}), .u8, &.{@intCast(blob_bytes)});
                continue;
            }
            if (isPlain8TripletField(tm.name)) {
                const suf_len: usize = if (std.mem.endsWith(u8, tm.name, ".hi2v7_row_scale")) ".hi2v7_row_scale".len else ".hi2v7_uniform_cid".len;
                const prefix = tm.name[0 .. tm.name.len - suf_len];
                if (sf.getTensor(try std.fmt.bufPrint(&pbuf, "{s}.hi2v7_codes", .{prefix})) != null) continue;
            }
            try model_pack.pushPlanSpec(allocator, &specs, tm.name, tm.dtype, tm.shapeSlice());
        }
    }
    for (0..num_layers) |l| {
        const lpath = try std.fmt.allocPrint(allocator, "{s}/layer_{d:0>2}.safetensors", .{ model_dir, l });
        defer allocator.free(lpath);
        var lsf = try st.SafetensorsFile.open(allocator, lpath);
        defer lsf.deinit();
        for (0..n_exp) |e| {
            const p13 = try std.fmt.bufPrint(&pbuf, "L{d}.moe.e{d}.w13", .{ l, e });
            const b13 = try measureRepackedExpertBytes(&lsf, p13, @intCast(2 * inter));
            try model_pack.pushPlanSpec(allocator, &specs, try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{p13}), .u8, &.{@intCast(b13)});
            try planSidecars(allocator, &specs, &lsf, p13, 2 * inter, H);

            const p2 = try std.fmt.bufPrint(&pbuf, "L{d}.moe.e{d}.w2", .{ l, e });
            const b2 = try measureRepackedExpertBytes(&lsf, p2, @intCast(H));
            try model_pack.pushPlanSpec(allocator, &specs, try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{p2}), .u8, &.{@intCast(b2)});
            try planSidecars(allocator, &specs, &lsf, p2, H, inter);
        }
    }

    if (vis_sf) |*sf| try planCompanionShard(allocator, &specs, sf, "vis.");
    if (mtp_sf) |*sf| try planCompanionShard(allocator, &specs, sf, "mtp.");
    try model_pack.pushPlanSpec(allocator, &specs, "meta.config_json", .u8, &.{cfg_json.len});
    if (gen_json) |gb| try model_pack.pushPlanSpec(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});

    const plan_items = try model_pack.allocPlanItems(allocator, specs.items);
    defer allocator.free(plan_items);

    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(num_layers),
        .vocab_size = @intCast(vocab_size),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(inter),
        .flags = (@as(u32, if (has_vis) 1 else 0)) |
            (@as(u32, if (has_mtp) 2 else 0)) |
            hix2pack.PACK_FLAG_SINGLE_COPY_MOE |
            hix2pack.PACK_FLAG_HI2_V7,
    };

    var sw = try hix2pack.PackStreamWriter.begin(allocator, tmp_path_z, meta, plan_items);
    defer sw.deinit();

    if (static_sf) |*sf| {
        for (sf.tensors) |*tm| {
            if (std.mem.endsWith(u8, tm.name, ".hi2v7_codes")) {
                const prefix = tm.name[0 .. tm.name.len - ".hi2v7_codes".len];
                const dims = try inferPlain8DimsFromStatic(sf, prefix);
                const blob = try repackHi2V7Plain8FieldsToBlob(allocator, sf, prefix, dims.rows, dims.cols);
                defer allocator.free(blob);
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{prefix}), blob);
                continue;
            }
            if (isPlain8TripletField(tm.name)) {
                const suf_len: usize = if (std.mem.endsWith(u8, tm.name, ".hi2v7_row_scale")) ".hi2v7_row_scale".len else ".hi2v7_uniform_cid".len;
                const prefix = tm.name[0 .. tm.name.len - suf_len];
                if (sf.getTensor(try std.fmt.bufPrint(&pbuf, "{s}.hi2v7_codes", .{prefix})) != null) continue;
            }
            try sw.writeNextEntry(tm.name, sf.tensorBytes(tm));
        }
    }

    for (0..num_layers) |l| {
        const lpath = try std.fmt.allocPrint(allocator, "{s}/layer_{d:0>2}.safetensors", .{ model_dir, l });
        defer allocator.free(lpath);
        var lsf = try st.SafetensorsFile.open(allocator, lpath);
        defer lsf.deinit();
        for (0..n_exp) |e| {
            const p13 = try std.fmt.bufPrint(&pbuf, "L{d}.moe.e{d}.w13", .{ l, e });
            const b13 = try qwen4_v7_pack.repackHi2V7ExpertFieldsToBlob(allocator, &lsf, p13, @intCast(2 * inter), @intCast(H), false);
            defer allocator.free(b13);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{p13}), b13);
            try writeSidecars(&sw, &lsf, p13);

            const p2 = try std.fmt.bufPrint(&pbuf, "L{d}.moe.e{d}.w2", .{ l, e });
            const b2 = try qwen4_v7_pack.repackHi2V7ExpertFieldsToBlob(allocator, &lsf, p2, @intCast(H), @intCast(inter), true);
            defer allocator.free(b2);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "{s}.hi2v7blob", .{p2}), b2);
            try writeSidecars(&sw, &lsf, p2);
        }
    }

    if (vis_sf) |*sf| try writeCompanionShard(&sw, sf, "vis.");
    if (mtp_sf) |*sf| try writeCompanionShard(&sw, sf, "mtp.");
    try sw.writeNextEntry("meta.config_json", cfg_json);
    if (gen_json) |gb| try sw.writeNextEntry("meta.generation_config_json", gb);

    const hdr = try sw.finish();
    try model_pack.renameTmpOver(allocator, tmp_path_z, out_pack_path);
    try out.print("[PASS] pack_inkling2_hi2v7 ({s}): entries={d} vis={} mtp={} payload={d:.2} GiB\n", .{
        out_pack_path,
        hdr.num_entries,
        has_vis,
        has_mtp,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    return hdr;
}

fn writeTestSafetensors(
    allocator: std.mem.Allocator,
    path: []const u8,
    specs: []const struct { name: []const u8, dtype: []const u8, shape: []const usize, data: []const u8 },
) !void {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{");
    var off: usize = 0;
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(allocator, ',');
        try hdr.appendSlice(allocator, "\"");
        try hdr.appendSlice(allocator, sp.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr.appendSlice(allocator, sp.dtype);
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        for (sp.shape, 0..) |d, si| {
            if (si > 0) try hdr.append(allocator, ',');
            var nb: [32]u8 = undefined;
            try hdr.appendSlice(allocator, try std.fmt.bufPrint(&nb, "{d}", .{d}));
        }
        var ob: [32]u8 = undefined;
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&ob, "{d}", .{off}));
        off += sp.data.len;
        try hdr.appendSlice(allocator, ",");
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&ob, "{d}", .{off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    const pz = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, path);
    const fd = try util.common.openFd(pz.ptr, .write_trunc, 0o644);
    defer util.common.closeFd(fd);
    var lb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lb, hdr.items.len, .little);
    try util.common.writeAllFd(fd, &lb);
    try util.common.writeAllFd(fd, hdr.items);
    for (specs) |sp| try util.common.writeAllFd(fd, sp.data);
}

fn writeTestFile(allocator: std.mem.Allocator, path: []const u8, body: []const u8) !void {
    const pz = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, path);
    const fd = try util.common.openFd(pz.ptr, .write_trunc, 0o644);
    defer util.common.closeFd(fd);
    try util.common.writeAllFd(fd, body);
}

test "inkling2 hi2_v7_pack detects HI2 v7 config, packs experts + vision + MTP, and selects HI2BLOB7 dispatch" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_v7 = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/v7", .{tmp.sub_path});
    defer alloc.free(dir_v7);
    const dir_v4 = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/v4", .{tmp.sub_path});
    defer alloc.free(dir_v4);
    const pack_out = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/inkling2_v7.hix2pack", .{tmp.sub_path});
    defer alloc.free(pack_out);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, dir_v7);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, dir_v4);

    // 1. Legacy v4.1 config must NOT be misclassified as HI2 v7.
    const cfg_v4_p = try std.fmt.allocPrint(alloc, "{s}/config.json", .{dir_v4});
    defer alloc.free(cfg_v4_p);
    try writeTestFile(alloc, cfg_v4_p,
        \\{"model_type":"inkling2_loop","quantization_config":{"quant_method":"hi2","version":"4.1"}}
    );
    try std.testing.expect(!isQadInkling2RunDir(alloc, dir_v4));

    // 2. Synthetic tiny Inkling-2-Mini HI2 v7 run directory (1 layer, 1 expert, H=128, I=128).
    const H: usize = 128;
    const I: usize = 128;
    const cfg_v7_p = try std.fmt.allocPrint(alloc, "{s}/config.json", .{dir_v7});
    defer alloc.free(cfg_v7_p);
    try writeTestFile(alloc, cfg_v7_p,
        \\{
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": { "quant_method": "hi2", "format_version": "7.0", "recipe": "3.75bpw", "has_vision": true, "has_mtp": true },
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "num_hidden_layers": 1,
        \\    "n_routed_experts": 1,
        \\    "intermediate_size": 128,
        \\    "vocab_size": 256,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 32,
        \\    "n_layers_per_attn_res_block": 1,
        \\    "loop_config": { "core_start": 0, "core_end": 0, "num_passes": 1, "gate_rank": 16 }
        \\  }
        \\}
    );
    try std.testing.expect(isQadInkling2RunDir(alloc, dir_v7));

    // Build synthetic plain8 (nw=64) codes for w13 [256, 128] and w2 [128, 128].
    const n_tiles_w13 = (2 * I / 16) * (H / 16);
    const n_tiles_w2 = (H / 16) * (I / 16);
    const codes_w13 = try alloc.alloc(u32, n_tiles_w13 * 64);
    defer alloc.free(codes_w13);
    @memset(codes_w13, 0x01020304);
    const rs_w13 = try alloc.alloc(u16, 2 * I);
    defer alloc.free(rs_w13);
    @memset(rs_w13, @bitCast(@as(f16, 0.125)));

    const codes_w2 = try alloc.alloc(u32, n_tiles_w2 * 64);
    defer alloc.free(codes_w2);
    @memset(codes_w2, 0x05060708);
    const rs_w2 = try alloc.alloc(u16, H);
    defer alloc.free(rs_w2);
    @memset(rs_w2, @bitCast(@as(f16, 0.25)));

    const l0_p = try std.fmt.allocPrint(alloc, "{s}/layer_00.safetensors", .{dir_v7});
    defer alloc.free(l0_p);
    try writeTestSafetensors(alloc, l0_p, &.{
        .{ .name = "L0.moe.e0.w13.hi2v7_codes", .dtype = "U32", .shape = &.{codes_w13.len}, .data = std.mem.sliceAsBytes(codes_w13) },
        .{ .name = "L0.moe.e0.w13.hi2v7_row_scale", .dtype = "F16", .shape = &.{rs_w13.len}, .data = std.mem.sliceAsBytes(rs_w13) },
        .{ .name = "L0.moe.e0.w2.hi2v7_codes", .dtype = "U32", .shape = &.{codes_w2.len}, .data = std.mem.sliceAsBytes(codes_w2) },
        .{ .name = "L0.moe.e0.w2.hi2v7_row_scale", .dtype = "F16", .shape = &.{rs_w2.len}, .data = std.mem.sliceAsBytes(rs_w2) },
    });

    const vis_data = [_]u8{ 0x3C, 0x00, 0x40, 0x00 };
    const vis_p = try std.fmt.allocPrint(alloc, "{s}/vision.safetensors", .{dir_v7});
    defer alloc.free(vis_p);
    try writeTestSafetensors(alloc, vis_p, &.{
        .{ .name = "model.visual.proj_out.weight", .dtype = "BF16", .shape = &.{2}, .data = &vis_data },
    });

    const mtp_data = [_]u8{ 0x11, 0x22, 0x33, 0x44 };
    const mtp_p = try std.fmt.allocPrint(alloc, "{s}/mtp.safetensors", .{dir_v7});
    defer alloc.free(mtp_p);
    try writeTestSafetensors(alloc, mtp_p, &.{
        .{ .name = "fuse_weight", .dtype = "BF16", .shape = &.{2}, .data = &mtp_data },
    });

    var log_buf: std.Io.Writer.Allocating = .init(alloc);
    defer log_buf.deinit();
    const hdr = try packQadInkling2RunAtomic(alloc, dir_v7, pack_out, &log_buf.writer);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V7) != 0);
    try std.testing.expect((hdr.meta.flags & 1) != 0); // vision
    try std.testing.expect((hdr.meta.flags & 2) != 0); // mtp

    var stream = try hix2pack.Hix2PackStream.open(alloc, pack_out, false, false);
    defer stream.deinit();
    try std.testing.expectEqual(Inkling2ExpertFormat.hi2blob7_v7, detectExpertFormat(&stream));
    try std.testing.expect(stream.getEntry("vis.proj_out.weight") != null);
    try std.testing.expect(stream.getEntry("mtp.fuse_weight") != null);

    // Validate HI2BLOB7 payloads round-trip cleanly through hi2_v7.parseBlob.
    const w13_blob = try stream.readEntryAlloc(alloc, "L0.moe.e0.w13.hi2v7blob");
    defer alloc.free(w13_blob);
    const v13 = try hi2_v7.parseBlob(w13_blob);
    try std.testing.expectEqual(@as(u32, 2 * I), v13.hdr.r_slice);
    try std.testing.expectEqual(@as(u32, H), v13.hdr.k_pad);
    try std.testing.expectEqual(@as(u8, 23), v13.hdr.uniform_cid);

    const w2_blob = try stream.readEntryAlloc(alloc, "L0.moe.e0.w2.hi2v7blob");
    defer alloc.free(w2_blob);
    const v2 = try hi2_v7.parseBlob(w2_blob);
    try std.testing.expectEqual(@as(u32, H), v2.hdr.r_slice);
    try std.testing.expectEqual(@as(u32, I), v2.hdr.k_pad);
    try std.testing.expectEqual(@as(u16, 128), v2.hdr.rot_out);
    try std.testing.expect((v2.hdr.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0);
}

test "inkling2 hi2_v7_pack repacks pre-quantized plain8 dense + padded lm_head losslessly and preserves legacy BF16" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_v7 = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/v7_p8", .{tmp.sub_path});
    defer alloc.free(dir_v7);
    const pack_out = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/inkling2_p8.hix2pack", .{tmp.sub_path});
    defer alloc.free(pack_out);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, dir_v7);

    const H: u32 = 128;
    const I: u32 = 128;
    const cfg_p = try std.fmt.allocPrint(alloc, "{s}/config.json", .{dir_v7});
    defer alloc.free(cfg_p);
    try writeTestFile(alloc, cfg_p,
        \\{
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "7.0",
        \\    "recipe": "3.75bpw",
        \\    "dense_dtype": "hi2v7_plain8",
        \\    "lm_head_dtype": "hi2v7_plain8",
        \\    "vision_dtype": "bfloat16",
        \\    "mtp_dtype": "bfloat16",
        \\    "has_vision": false,
        \\    "has_mtp": false
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "num_hidden_layers": 1,
        \\    "n_routed_experts": 1,
        \\    "intermediate_size": 128,
        \\    "vocab_size": 34,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 32,
        \\    "n_layers_per_attn_res_block": 1,
        \\    "loop_config": { "core_start": 0, "core_end": 0, "num_passes": 1, "gate_rank": 16 }
        \\  }
        \\}
    );

    // Pre-quantized plain8 unembed (padded 34 -> 48) + wq_du (16 x 128) + legacy BF16 embed_norm & wk_dv.
    const u_rows: u32 = 48;
    const u_nw: usize = (u_rows / 16) * (H / 16) * 64;
    const u_codes = try alloc.alloc(u32, u_nw);
    defer alloc.free(u_codes);
    @memset(u_codes, 0x11223344);
    const u_rs = try alloc.alloc(f32, u_rows);
    defer alloc.free(u_rs);
    @memset(u_rs, 0.25);
    @memset(u_rs[34..48], 0.0);

    const q_rows: u32 = 16;
    const q_nw: usize = (q_rows / 16) * (H / 16) * 64;
    const q_codes = try alloc.alloc(u32, q_nw);
    defer alloc.free(q_codes);
    @memset(q_codes, 0x55667788);
    const q_rs = try alloc.alloc(f32, q_rows);
    defer alloc.free(q_rs);
    @memset(q_rs, 0.125);
    const cid_p8 = [_]u8{23};
    const bf16_data = [_]u8{ 0x3F, 0x80, 0x40, 0x00 };

    const static_p = try std.fmt.allocPrint(alloc, "{s}/static.safetensors", .{dir_v7});
    defer alloc.free(static_p);
    try writeTestSafetensors(alloc, static_p, &.{
        .{ .name = "model.llm.unembed.hi2v7_codes", .dtype = "U32", .shape = &.{u_codes.len}, .data = std.mem.sliceAsBytes(u_codes) },
        .{ .name = "model.llm.unembed.hi2v7_row_scale", .dtype = "F32", .shape = &.{u_rs.len}, .data = std.mem.sliceAsBytes(u_rs) },
        .{ .name = "model.llm.unembed.hi2v7_uniform_cid", .dtype = "U8", .shape = &.{1}, .data = &cid_p8 },
        .{ .name = "model.llm.layers.0.attn.wq_du.hi2v7_codes", .dtype = "U32", .shape = &.{q_codes.len}, .data = std.mem.sliceAsBytes(q_codes) },
        .{ .name = "model.llm.layers.0.attn.wq_du.hi2v7_row_scale", .dtype = "F32", .shape = &.{q_rs.len}, .data = std.mem.sliceAsBytes(q_rs) },
        .{ .name = "model.llm.layers.0.attn.wq_du.hi2v7_uniform_cid", .dtype = "U8", .shape = &.{1}, .data = &cid_p8 },
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &bf16_data },
        .{ .name = "model.llm.layers.0.attn.wk_dv.weight", .dtype = "BF16", .shape = &.{2}, .data = &bf16_data },
    });

    const w13_codes = try alloc.alloc(u32, (2 * I / 16) * (H / 16) * 64);
    defer alloc.free(w13_codes);
    @memset(w13_codes, 0x01020304);
    const w13_rs = try alloc.alloc(u16, 2 * I);
    defer alloc.free(w13_rs);
    @memset(w13_rs, @bitCast(@as(f16, 0.125)));
    const w2_codes = try alloc.alloc(u32, (H / 16) * (I / 16) * 64);
    defer alloc.free(w2_codes);
    @memset(w2_codes, 0x05060708);
    const w2_rs = try alloc.alloc(u16, H);
    defer alloc.free(w2_rs);
    @memset(w2_rs, @bitCast(@as(f16, 0.25)));
    const l0_p = try std.fmt.allocPrint(alloc, "{s}/layer_00.safetensors", .{dir_v7});
    defer alloc.free(l0_p);
    try writeTestSafetensors(alloc, l0_p, &.{
        .{ .name = "L0.moe.e0.w13.hi2v7_codes", .dtype = "U32", .shape = &.{w13_codes.len}, .data = std.mem.sliceAsBytes(w13_codes) },
        .{ .name = "L0.moe.e0.w13.hi2v7_row_scale", .dtype = "F16", .shape = &.{w13_rs.len}, .data = std.mem.sliceAsBytes(w13_rs) },
        .{ .name = "L0.moe.e0.w2.hi2v7_codes", .dtype = "U32", .shape = &.{w2_codes.len}, .data = std.mem.sliceAsBytes(w2_codes) },
        .{ .name = "L0.moe.e0.w2.hi2v7_row_scale", .dtype = "F16", .shape = &.{w2_rs.len}, .data = std.mem.sliceAsBytes(w2_rs) },
    });

    var log_buf: std.Io.Writer.Allocating = .init(alloc);
    defer log_buf.deinit();
    _ = try packQadInkling2RunAtomic(alloc, dir_v7, pack_out, &log_buf.writer);

    var stream = try hix2pack.Hix2PackStream.open(alloc, pack_out, false, false);
    defer stream.deinit();

    // Sentinel check: pre-quantized plain8 code words & scales preserved verbatim (no double-quant).
    const u_blob = try stream.readEntryAlloc(alloc, "model.llm.unembed.hi2v7blob");
    defer alloc.free(u_blob);
    const uv = try hi2_v7.parseBlob(u_blob);
    try std.testing.expectEqual(@as(u32, u_rows), uv.hdr.r_slice);
    try std.testing.expectEqual(@as(u32, H), uv.hdr.k_pad);
    try std.testing.expectEqual(@as(u8, 23), uv.hdr.uniform_cid);
    try std.testing.expectEqual(@as(u16, 128), uv.hdr.rot_in);
    try std.testing.expectEqual(@as(u16, 1), uv.hdr.rot_out);
    try std.testing.expectEqual(@as(u32, 0x11223344), uv.codes[0]);
    try std.testing.expectEqual(@as(u32, 0x11223344), uv.codes[u_nw - 1]);
    try std.testing.expectEqual(@as(f32, 0.25), uv.row_scale[0]);
    try std.testing.expectEqual(@as(f32, 0.0), uv.row_scale[34]);

    const q_blob = try stream.readEntryAlloc(alloc, "model.llm.layers.0.attn.wq_du.hi2v7blob");
    defer alloc.free(q_blob);
    const qv = try hi2_v7.parseBlob(q_blob);
    try std.testing.expectEqual(@as(u32, 0x55667788), qv.codes[0]);
    try std.testing.expectEqual(@as(f32, 0.125), qv.row_scale[0]);

    // Legacy BF16 tensors pass through verbatim, and raw triplet fields are not leaked.
    try std.testing.expect(stream.getEntry("model.llm.unembed.hi2v7_codes") == null);
    try std.testing.expect(stream.getEntry("model.llm.unembed.hi2v7_row_scale") == null);
    try std.testing.expect(stream.getEntry("model.llm.unembed.hi2v7_uniform_cid") == null);
    try std.testing.expect(stream.getEntry("model.llm.embed_norm.weight") != null);
    try std.testing.expect(stream.getEntry("model.llm.layers.0.attn.wk_dv.weight") != null);

    // Fail-closed validation on wrong codec ID (9 != 23).
    const bad_p = try std.fmt.allocPrint(alloc, "{s}/bad_static.safetensors", .{dir_v7});
    defer alloc.free(bad_p);
    const bad_cid = [_]u8{9};
    try writeTestSafetensors(alloc, bad_p, &.{
        .{ .name = "d.hi2v7_codes", .dtype = "U32", .shape = &.{q_codes.len}, .data = std.mem.sliceAsBytes(q_codes) },
        .{ .name = "d.hi2v7_row_scale", .dtype = "F32", .shape = &.{q_rs.len}, .data = std.mem.sliceAsBytes(q_rs) },
        .{ .name = "d.hi2v7_uniform_cid", .dtype = "U8", .shape = &.{1}, .data = &bad_cid },
    });
    var bad_sf = try st.SafetensorsFile.open(alloc, bad_p);
    defer bad_sf.deinit();
    try std.testing.expectError(error.InvalidPlain8CodecId, repackHi2V7Plain8FieldsToBlob(alloc, &bad_sf, "d", q_rows, H));
}
