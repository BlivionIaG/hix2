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
const fwht_host = @import("../../loader/fwht_host.zig");
const hi2_v7 = @import("../../quant/hi2_v7.zig");
const hi2_v7_loader = @import("../../quant/hi2_v7_loader.zig");
const qwen4_v7_moe_abi = @import("../qwen4/qwen4_hi2v7_moe_abi.zig");
const qwen4_v7_pack = @import("../qwen4/hi2_v7_pack.zig");
const model_pack = @import("../pack.zig");

pub const QAD_INKLING2_SCHEMA: []const u8 = "qad_inkling2_run_v1";

pub const Inkling2ExpertFormat = enum {
    hi2blob1_legacy,
    hi2blob7_v7,
};

pub const V7DenseLayerWeights = struct {
    w_q: ?hi2_v7_loader.Hi2V7Mat = null,
    w_k: ?hi2_v7_loader.Hi2V7Mat = null,
    w_v: ?hi2_v7_loader.Hi2V7Mat = null,
    w_gate: ?hi2_v7_loader.Hi2V7Mat = null,
    w_o: ?hi2_v7_loader.Hi2V7Mat = null,
};

pub fn isNativePlain8Header(hdr: *const hi2_v7.Hi2V7BlobHeader) bool {
    return hdr.uniform_cid == abi.HIX2_HI2V7_CID_PLAIN8 and
        hdr.num_slices == 1 and
        hdr.blk_k == 0 and
        (hdr.flags & abi.HIX2_HI2V7_FLAG_SOA) == 0 and
        (hdr.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) == 0 and
        hdr.rot_out == 1 and
        hdr.k_out == 0 and
        hdr.rot_in > 0;
}

pub fn isV7NativePlain8LmHeadName(name: []const u8) bool {
    return std.mem.eql(u8, name, "model.llm.unembed.hi2v7blob") or
        std.mem.eql(u8, name, "lm_head.hi2v7blob");
}

pub fn isV7NativePlain8DenseName(name: []const u8) bool {
    if (!std.mem.endsWith(u8, name, ".hi2v7blob")) return false;
    return std.mem.endsWith(u8, name, ".attn.wq_du.hi2v7blob") or
        std.mem.endsWith(u8, name, ".attn.wk_dv.hi2v7blob") or
        std.mem.endsWith(u8, name, ".attn.wv_dv.hi2v7blob") or
        std.mem.endsWith(u8, name, ".attn.gate_attn.hi2v7blob") or
        std.mem.endsWith(u8, name, ".attn.wo_ud.hi2v7blob") or
        std.mem.endsWith(u8, name, ".w_q.hi2v7blob") or
        std.mem.endsWith(u8, name, ".w_k.hi2v7blob") or
        std.mem.endsWith(u8, name, ".w_v.hi2v7blob") or
        std.mem.endsWith(u8, name, ".w_gate.hi2v7blob") or
        std.mem.endsWith(u8, name, ".w_o.hi2v7blob");
}

pub fn isV7NativePlain8ColShardName(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".attn.wo_ud.hi2v7blob") or
        std.mem.endsWith(u8, name, ".w_o.hi2v7blob");
}

fn hasPlain8Sidecars(stream: *const hix2pack.Hix2PackStream, blob_name: []const u8) bool {
    const suffix = ".hi2v7blob";
    if (!std.mem.endsWith(u8, blob_name, suffix)) return false;
    const prefix = blob_name[0 .. blob_name.len - suffix.len];
    var sbuf: [320]u8 = undefined;
    const sm_name = std.fmt.bufPrint(&sbuf, "{s}.hi2v7_scale_mult", .{prefix}) catch return true;
    if (stream.getEntry(sm_name) != null) return true;
    const ics_name = std.fmt.bufPrint(&sbuf, "{s}.hi2v7_inv_col_scale", .{prefix}) catch return true;
    if (stream.getEntry(ics_name) != null) return true;
    return false;
}

/// Returns true when `e` is a native `plain8` `HI2BLOB7` static dense/lm_head blob
/// eligible to stay quantized on device without FP16 decoding or sym-I8 shadow allocation.
pub fn isNativePlain8BlobEntry(
    stream: *const hix2pack.Hix2PackStream,
    e: *const hix2pack.Hix2PackEntry,
    tp_world: u32,
) !bool {
    const is_lm = isV7NativePlain8LmHeadName(e.name);
    const is_dense = isV7NativePlain8DenseName(e.name);
    if (!is_lm and !is_dense) return false;
    if (hasPlain8Sidecars(stream, e.name)) return false;
    var hdr_buf: [@sizeOf(hi2_v7.Hi2V7BlobHeader)]u8 = undefined;
    try stream.readEntryRange(e, 0, &hdr_buf);
    var hdr: hi2_v7.Hi2V7BlobHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    _ = try hi2_v7.validateBlobHeader(&hdr);
    if (!isNativePlain8Header(&hdr)) return false;
    const w: u32 = @max(@as(u32, 1), tp_world);
    if (isV7NativePlain8ColShardName(e.name)) {
        if ((hdr.k_pad % w) != 0) return false;
        const k_loc = hdr.k_pad / w;
        return (k_loc % hi2_v7.TILE_W_V7) == 0 and (k_loc % hdr.rot_in) == 0 and (hdr.r_slice % hi2_v7.TILE_H_V7) == 0;
    }
    if ((hdr.r_slice % w) != 0) return false;
    const r_loc = hdr.r_slice / w;
    return (r_loc % hi2_v7.TILE_H_V7) == 0 and (hdr.k_pad % hi2_v7.TILE_W_V7) == 0;
}

/// Loads a `plain8` `HI2BLOB7` static dense/unembed tensor directly onto device VRAM,
/// row-sharding or K-sharding cleanly without FP16 dequantization.
/// Returns `null` if no eligible native `plain8` blob exists so callers keep FP16 fallback.
pub fn tryLoadPlain8BlobMat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: anytype,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    blob_alts: []const []const u8,
    glob_rows: u32,
    glob_cols: u32,
    row_lo: u32,
    row_count: u32,
    col_lo: u32,
    col_count: u32,
) !?hi2_v7_loader.Hi2V7Mat {
    if (!is_v7) return null;
    const be = resolveEntry(stream, blob_alts) orelse return null;
    if (hasPlain8Sidecars(stream, be.name)) return null;
    var hdr_buf: [@sizeOf(hi2_v7.Hi2V7BlobHeader)]u8 = undefined;
    try stream.readEntryRange(be, 0, &hdr_buf);
    var hdr: hi2_v7.Hi2V7BlobHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    _ = try hi2_v7.validateBlobHeader(&hdr);
    if (!isNativePlain8Header(&hdr)) return null;
    if (hdr.r_slice != glob_rows or hdr.k_pad != glob_cols) return null;
    if ((row_lo % hi2_v7.TILE_H_V7) != 0 or (row_count % hi2_v7.TILE_H_V7) != 0 or row_lo + row_count > glob_rows) return null;
    if ((col_lo % hi2_v7.TILE_W_V7) != 0 or (col_count % hi2_v7.TILE_W_V7) != 0 or col_lo + col_count > glob_cols) return null;
    const is_row_shard = (row_lo != 0 or row_count != glob_rows);
    const is_col_shard = (col_lo != 0 or col_count != glob_cols);
    if (is_row_shard and is_col_shard) return null;
    if (is_col_shard and ((col_lo % hdr.rot_in) != 0 or (col_count % hdr.rot_in) != 0)) return null;

    const raw = try stream.readEntryAlloc(allocator, be.name);
    defer allocator.free(raw);
    if (is_row_shard) {
        const sliced = try hi2_v7.sliceHi2V7BlobRowSharded(allocator, raw, row_lo, row_count);
        defer allocator.free(sliced);
        return try hi2_v7_loader.uploadHi2V7Blob(device, arena, sliced, .{}, row_count, col_count);
    }
    if (is_col_shard) {
        const sliced = try hi2_v7.sliceHi2V7BlobKShard(allocator, raw, col_lo, col_count);
        defer allocator.free(sliced);
        return try hi2_v7_loader.uploadHi2V7Blob(device, arena, sliced, .{}, row_count, col_count);
    }
    return try hi2_v7_loader.uploadHi2V7Blob(device, arena, raw, .{}, row_count, col_count);
}

pub fn canSharePlain8ActQuant(a: hi2_v7_loader.Hi2V7Mat, b: hi2_v7_loader.Hi2V7Mat) bool {
    return a.cols == b.cols and
        a.rot_in == b.rot_in and
        a.col_off == b.col_off and
        a.col_seed == b.col_seed and
        a.inv_col_scale_va == b.inv_col_scale_va;
}

pub fn dispatchPlain8MatPreQuanted(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: hi2_v7_loader.Hi2V7Kernels,
    mat: hi2_v7_loader.Hi2V7Mat,
    x_i8_va: u64,
    x_sc_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    try hi2_v7_loader.launchMatmul(
        device,
        q,
        k,
        mat,
        x_i8_va,
        x_sc_va,
        0,
        out_va,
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

pub fn dispatchPlain8Mat(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: hi2_v7_loader.Hi2V7Kernels,
    mat: hi2_v7_loader.Hi2V7Mat,
    x_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    out_va: u64,
    m_tokens: u32,
    out_f32: bool,
    use_slc: bool,
    opts: hal.DispatchOpts,
) !void {
    try hi2_v7_loader.launchFwhtQuantI8WithColOff(
        device,
        q,
        k,
        x_va,
        mat.inv_col_scale_va,
        x_i8_va,
        x_sc_va,
        m_tokens,
        mat.cols,
        mat.rot_in,
        mat.col_off,
        mat.col_seed,
        opts,
    );
    try dispatchPlain8MatPreQuanted(
        device,
        q,
        k,
        mat,
        x_i8_va,
        x_sc_va,
        out_va,
        m_tokens,
        out_f32,
        use_slc,
        .{ .barrier = true, .flush_doorbell = false },
    );
}

pub fn formatShapeMismatch(buf: []u8, name: []const u8, expected: usize, got: usize) []const u8 {
    return std.fmt.bufPrint(buf, "inkling2 shape mismatch for '{s}': expected {d}, got {d}", .{ name, expected, got }) catch "inkling2 shape mismatch";
}

pub fn failShapeMismatch(name: []const u8, expected: usize, got: usize) error{ShapeMismatch} {
    if (!@import("builtin").is_test) {
        var buf: [384]u8 = undefined;
        std.log.err("{s}", .{formatShapeMismatch(&buf, name, expected, got)});
    }
    return error.ShapeMismatch;
}

pub fn failShapeMismatchDetail(name: []const u8, comptime fmt: []const u8, args: anytype) error{ShapeMismatch} {
    if (!@import("builtin").is_test) {
        std.log.err("inkling2 shape mismatch for '{s}': " ++ fmt, .{name} ++ args);
    }
    return error.ShapeMismatch;
}

/// Returns true iff `eid` is owned by `tp_rank` under expert-parallel sharding.
pub fn isV7ExpertOwned(eid: usize, tp_world: u32, tp_rank: u32) bool {
    if (tp_world <= 1) return true;
    return (eid % @as(usize, tp_world)) == @as(usize, tp_rank);
}

/// Parses the routed expert index `e` from `L{l}.moe.e{e}.*` HI2-v7 entries.
pub fn parseV7MoeExpertIdx(name: []const u8) ?usize {
    if (!std.mem.startsWith(u8, name, "L")) return null;
    const marker = ".moe.e";
    const pos = std.mem.indexOf(u8, name, marker) orelse return null;
    const rest = name[pos + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse rest.len;
    if (dot == 0) return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

/// Returns true iff `name` refers to a routed-expert HI2-v7 pack entry or sidecar.
pub fn isV7MoeEntry(name: []const u8) bool {
    return parseV7MoeExpertIdx(name) != null;
}

/// Returns the MoE intermediate width allocated and dispatched per rank.
/// HI2-v7 uses expert-parallel sharding under TP>1, keeping full `inter_glob`.
pub fn interMoe(expert_format: Inkling2ExpertFormat, inter_glob: u32, inter_local: u32, tp_world: u32) u32 {
    if (expert_format == .hi2blob7_v7 and tp_world > 1) return inter_glob;
    return inter_local;
}

/// Computes the maximum rotated activation width needed across dense/MoE scratch buffers.
pub fn moeMaxRotCols(hidden_size: usize, tp_k_pad: u32, inter_moe: u32) usize {
    return @max(hidden_size, @max(@as(usize, tp_k_pad), @as(usize, inter_moe)));
}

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
    x_clean_va: u64,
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
    try hi2_v7_loader.launchStripAndFwhtQuantI8WithColOffAndStride(
        device,
        q,
        k,
        mat,
        x_raw_va,
        x_clean_va,
        x_i8_va,
        x_sc_va,
        m_tokens,
        mat.cols,
        mat.cols,
        false,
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

/// Dispatches a full routed-expert MoE layer for native `HI2BLOB7` packs using
/// `dispatchExpertProjV7` (`w13`), fused softcapped SwiGLU + FWHT quant (`k.fwht_quant_i8`
/// with `HIX2_ACT_SWIGLU_SOFTCAPPED`), and `launchMatmulWithScratch` (`w2`, handling
/// `rot_out = 128` unrotation via `f32_scratch_va`). Under `tp_world > 1`, executes
/// expert-parallel ownership (`eid % tp_world == tp_rank`) after asynchronously zeroing
/// `exp_outs_va` via `zero_u32_k` so the caller's weighted-sum + all-reduce sums cleanly.
fn zeroGpuBytes(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    z_k: hal.KernelDesc,
    va: u64,
    out_bytes: usize,
    cu_count: u32,
    opts: hal.DispatchOpts,
) !void {
    if (out_bytes == 0) return;
    if ((out_bytes & 3) != 0) return error.InvalidHi2V7Shape;
    const n_words: u32 = @intCast(out_bytes / 4);
    const z_args = abi.Hix2ZeroU32Args{
        .va = va,
        .n_words = n_words,
        .pad = 0,
    };
    const cta_cap: u32 = if (cu_count > 0) cu_count else 64;
    const grid_x: u32 = @max(@as(u32, 1), @min(cta_cap, (n_words + 255) / 256));
    try device.submitKernelEx(q, z_k, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&z_args), null, opts);
}

pub fn dispatchMoeExpertsV7(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: hi2_v7_loader.Hi2V7Kernels,
    w13_mats: []const hi2_v7_loader.Hi2V7Mat,
    w2_mats: []const hi2_v7_loader.Hi2V7Mat,
    rids_host: []const u32,
    ln2_va: u64,
    gu_va: u64,
    exp_outs_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    x_clean_va: u64,
    f32_scratch_va: u64,
    f32_scratch_bytes: usize,
    top_k: u32,
    hidden_size: u32,
    inter_size: u32,
    gate_cap: f32,
    up_cap: f32,
    tp_world: u32,
    tp_rank: u32,
    zero_u32_k: ?hal.KernelDesc,
    first_opts: hal.DispatchOpts,
) !void {
    if (w13_mats.len == 0 or w13_mats.len != w2_mats.len) return error.InvalidExpertIndex;
    if (top_k == 0 or hidden_size == 0 or inter_size == 0) return error.InvalidHi2V7Shape;
    const pipe_opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
    var did_first: bool = false;
    if (tp_world > 1) {
        if (tp_rank >= tp_world) return error.InvalidTpGeometry;
        const out_bytes = try std.math.mul(usize, rids_host.len, @as(usize, hidden_size) * @sizeOf(u16));
        if (out_bytes > 0) {
            const z_k = zero_u32_k orelse return error.MissingZeroKernel;
            try zeroGpuBytes(device, q, z_k, exp_outs_va, out_bytes, 0, first_opts);
        } else {
            try device.submitBarrierEx(q, &.{}, null, first_opts);
        }
        did_first = true;
    }
    for (rids_host, 0..) |rid, p| {
        const eid: usize = @intCast(rid % @as(u32, @intCast(w13_mats.len)));
        if (!isV7ExpertOwned(eid, tp_world, tp_rank)) continue;
        if (w13_mats[eid].desc_va == 0 or w2_mats[eid].desc_va == 0) return error.InvalidExpertIndex;
        const tok: usize = p / @as(usize, top_k);
        const x_tok_va = ln2_va + @as(u64, tok) * hidden_size * @sizeOf(u16);
        const gu_pair_va = gu_va + @as(u64, p) * (2 * @as(u64, inter_size)) * @sizeOf(u16);
        const out_pair_va = exp_outs_va + @as(u64, p) * hidden_size * @sizeOf(u16);

        try dispatchExpertProjV7(
            device,
            q,
            k,
            w13_mats[eid],
            x_tok_va,
            x_clean_va,
            x_i8_va,
            x_sc_va,
            gu_pair_va,
            f32_scratch_va,
            f32_scratch_bytes,
            1,
            false,
            true,
            if (!did_first) first_opts else pipe_opts,
        );
        did_first = true;

        const m2 = w2_mats[eid];
        if ((inter_size % m2.rot_in) != 0) return error.InvalidHi2V7Shape;
        if (m2.k_out > 0) return error.UnsupportedHi2V7OutlierStrip;
        const sw_args = abi.Hix2FwhtQuantI8Args{
            .x_va = gu_pair_va,
            .inv_col_scale_va = m2.inv_col_scale_va,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = x_i8_va,
            .out_sc_va = x_sc_va,
            .n_rows = 1,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = inter_size,
            .rot_in = m2.rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_SOFTCAPPED,
            .gate_cap = gate_cap,
            .up_cap = up_cap,
            .col_off = 0,
            .seed = m2.col_seed,
        };
        try device.submitKernelEx(q, k.fwht_quant_i8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, pipe_opts);

        try hi2_v7_loader.launchMatmulWithScratch(
            device,
            q,
            k,
            m2,
            x_i8_va,
            x_sc_va,
            gu_pair_va,
            out_pair_va,
            f32_scratch_va,
            f32_scratch_bytes,
            1,
            hidden_size,
            inter_size,
            2 * inter_size,
            false,
            false,
            true,
            pipe_opts,
        );
    }
    if (!did_first) {
        try device.submitBarrierEx(q, &.{}, null, first_opts);
    }
}

pub const GroupedV7Scratch = struct {
    rids_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    swiglu_f16_va: u64,
    sorted_ids_va: u64 = 0,
    cta_info_va: u64 = 0,
    num_ctas_va: u64 = 0,
    sorted_ids_bytes: usize = 0,
    cta_info_bytes: usize = 0,
    gu_bytes: usize = 0,
    moe_sort_hist_k: ?hal.KernelDesc = null,
    moe_sort_scatter_k: ?hal.KernelDesc = null,
    zero_u32_k: ?hal.KernelDesc = null,
    softcap_swiglu_fwht_k: ?hal.KernelDesc = null,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    cu_count: u32 = 0,
};

pub fn moeMaxCtas(pairs: u32, n_exp: u32, bm: u32) u32 {
    const nonempty: u64 = @min(pairs, n_exp);
    return @intCast((@as(u64, pairs) + (@as(u64, bm) - 1) * nonempty) / bm);
}

pub fn moeSortedW13Flags(ep_bits: u32, w13_has_k_out: bool, top_k: u32) u32 {
    if (!w13_has_k_out or top_k <= 1) return ep_bits;
    std.debug.assert(top_k <= abi.HIX2_HI2V7_X_RAW_DIV_MASK);
    return ep_bits | (top_k << abi.HIX2_HI2V7_X_RAW_DIV_SHIFT);
}

pub fn hipSortedEpBits(tp_world: u32, tp_rank: u32) u32 {
    if (tp_world <= 1) return 0;
    return (tp_world << 8) | (tp_rank << 16);
}

pub fn hipSortedSortCtas(pairs: u32, eff_exp: u32, cu_count: u32, gu_bytes: usize) u32 {
    if (eff_exp == 0 or pairs == 0) return 0;
    const max_g_mem: u32 = @intCast(@min(@as(usize, 32), gu_bytes / (@as(usize, eff_exp) * @sizeOf(u32))));
    if (max_g_mem == 0) return 0;
    const pairs_ctas: u32 = (pairs + 255) / 256;
    const eff_cu: u32 = if (cu_count > 0) cu_count else pairs_ctas;
    return @max(@as(u32, 1), @min(pairs_ctas, @min(eff_cu, max_g_mem)));
}

pub const HipSortedMoePlan = struct {
    tile_bm: u32,
    use_wmma: bool,
    p3tri_w13_ok: bool,
    p3tri_w2_ok: bool,
    w13_has_k_out: bool,
    ref_rot_in: u16,
    ref_col_seed: u32,
    ref_col_off: u32,
    eff_exp: u32,
    ep_bits: u32,
    g_sort_par: u32,
    moe_grid_y: u32,
};

fn isP3TriCodec(cid: u8) bool {
    return cid == 5 or cid == 6 or cid == 9 or cid == 10 or cid == 17 or cid == 18 or cid == 38 or cid == abi.HIX2_HI2V7_CID_PLAIN8;
}

pub fn planHipSortedMoeV7(
    k: hi2_v7_loader.Hi2V7Kernels,
    w13_mats: []const hi2_v7_loader.Hi2V7Mat,
    w2_mats: []const hi2_v7_loader.Hi2V7Mat,
    m_tokens: u32,
    top_k: u32,
    hidden_size: u32,
    inter_size: u32,
    sc: GroupedV7Scratch,
) ?HipSortedMoePlan {
    if (k.is_metal) return null;
    if (sc.moe_sort_hist_k == null or sc.moe_sort_scatter_k == null) return null;
    const n_exp: u32 = @intCast(w13_mats.len);
    const pairs: u32 = m_tokens * top_k;
    if (m_tokens < 16 or pairs < 64 or n_exp == 0 or n_exp != w2_mats.len or n_exp > 512) return null;
    if (((2 * inter_size) % 128) != 0 or (hidden_size % 128) != 0) return null;
    if (sc.sorted_ids_va == 0 or sc.cta_info_va == 0 or sc.num_ctas_va == 0) return null;
    if (sc.sorted_ids_bytes < @as(usize, pairs) * @sizeOf(i32)) return null;

    if (sc.tp_world > 1) {
        if (sc.tp_world > 255 or sc.tp_rank >= sc.tp_world or (n_exp % sc.tp_world) != 0) return null;
        if (sc.zero_u32_k == null or ((@as(usize, pairs) * hidden_size * @sizeOf(u16)) % 4) != 0) return null;
    }
    const eff_exp: u32 = if (sc.tp_world > 1) (n_exp / sc.tp_world) else n_exp;
    if (eff_exp == 0 or eff_exp > 512) return null;

    const want_wmma = k.is_rdna3 and
        k.moe_gemm_sorted_wmma_bm32 != null and
        k.moe_gemm_sorted_wmma_bm64 != null and
        k.moe_gemm_sorted_wmma_bm32_unrot128 != null and
        k.moe_gemm_sorted_wmma_bm64_unrot128 != null;
    const want_sdot4 = k.moe_gemm_sorted_sdot4_bm32 != null and k.moe_gemm_sorted_sdot4_bm32_unrot128 != null;
    if (!want_wmma and !want_sdot4) return null;

    var bm128_codecs_ok = true;
    var p3tri_w13_ok = true;
    var p3tri_w2_ok = true;
    var uniform_w13_fwht = true;
    var ref_rot_in: u16 = 0;
    var ref_col_seed: u32 = 0;
    var ref_col_off: u32 = 0;
    var has_ref = false;
    var w13_has_k_out = false;
    var owned_w13: usize = 0;
    var owned_w2: usize = 0;

    for (w13_mats) |m13| {
        if (m13.desc_va == 0) continue;
        owned_w13 += 1;
        if (m13.k_out > 0) w13_has_k_out = true;
        if (m13.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID or (m13.blk_k != 0 and m13.exp_u4_va != 0)) return null;
        if (!isP3TriCodec(m13.uniform_cid)) {
            p3tri_w13_ok = false;
            bm128_codecs_ok = false;
        }
        if (m13.inv_col_scale_va != 0) {
            uniform_w13_fwht = false;
        } else if (!has_ref) {
            ref_rot_in = m13.rot_in;
            ref_col_seed = m13.col_seed;
            ref_col_off = m13.col_off;
            has_ref = true;
        } else if (m13.rot_in != ref_rot_in or m13.col_seed != ref_col_seed or m13.col_off != ref_col_off) {
            uniform_w13_fwht = false;
        }
    }
    for (w2_mats) |m2| {
        if (m2.desc_va == 0) continue;
        owned_w2 += 1;
        if (m2.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID or m2.rot_out != 128 or (m2.blk_k != 0 and m2.exp_u4_va != 0)) return null;
        if (!isP3TriCodec(m2.uniform_cid)) {
            p3tri_w2_ok = false;
            bm128_codecs_ok = false;
        }
    }
    if (owned_w13 == 0 or owned_w2 == 0) return null;
    if (w13_has_k_out and top_k > abi.HIX2_HI2V7_X_RAW_DIV_MASK) return null;
    if (!w13_has_k_out and (!uniform_w13_fwht or !has_ref or ref_rot_in == 0 or (hidden_size % ref_rot_in) != 0)) return null;

    const can_bm128 = want_wmma and bm128_codecs_ok and pairs >= 24576 and
        k.moe_gemm_sorted_wmma_bm128 != null and k.moe_gemm_sorted_wmma_bm128_unrot128 != null;
    const can_sdot4_bm64 = !want_wmma and p3tri_w13_ok and p3tri_w2_ok and
        @as(u64, pairs) >= @as(u64, eff_exp) * 24 and
        k.moe_gemm_sorted_sdot4_bm64_p3tri != null and k.moe_gemm_sorted_sdot4_bm64_unrot128_p3tri != null;
    const tile_bm: u32 = if (want_wmma)
        (if (can_bm128) 128 else if (pairs >= 12288) 64 else 32)
    else if (can_sdot4_bm64)
        64
    else
        32;

    const moe_grid_y = moeMaxCtas(pairs, eff_exp, tile_bm);
    if (sc.cta_info_bytes < @as(usize, moe_grid_y) * @sizeOf(abi.Hix2MoeCtaInfo)) return null;
    const g_sort_par = hipSortedSortCtas(pairs, eff_exp, sc.cu_count, sc.gu_bytes);
    if (g_sort_par == 0) return null;

    return .{
        .tile_bm = tile_bm,
        .use_wmma = want_wmma,
        .p3tri_w13_ok = p3tri_w13_ok,
        .p3tri_w2_ok = p3tri_w2_ok,
        .w13_has_k_out = w13_has_k_out,
        .ref_rot_in = ref_rot_in,
        .ref_col_seed = ref_col_seed,
        .ref_col_off = ref_col_off,
        .eff_exp = eff_exp,
        .ep_bits = hipSortedEpBits(sc.tp_world, sc.tp_rank),
        .g_sort_par = g_sort_par,
        .moe_grid_y = moe_grid_y,
    };
}

/// Dispatches an entire routed-expert MoE layer on Metal 4 or HIP using the shared
/// model-agnostic grouped `hi2_v7` kernels with ZERO host round-trips:
/// - Metal Prefill (`pairs >= 64`): `moe_fwht_i8` -> `moe_sort_tiles_1cta` -> NAX `bm64` (or `bm16`) `w13`
///   -> `softcapped_swiglu_f16` -> `moe_fwht_i8` -> NAX `bm64` (or `bm16`) `w2_unrot128`.
/// - Metal Decode (`pairs < 64`): `moe_fwht_i8` -> `moe_gemv_pair[_f32]`
///   -> `softcapped_swiglu_f16` -> `moe_fwht_i8` -> `moe_gemv_pair_unrot128` (`block=512`).
/// - HIP (EP-safe, skips `desc_va == 0` by zeroing `out_va` in-kernel):
///   `moe_fwht_i8` -> `moe_gemv_pair[_sk4[_p3tri]]` -> `softcapped_swiglu_f16`
///   -> `moe_fwht_i8` -> `moe_gemv_pair_unrot128[_p3tri]` (`block=1024`).
pub fn canUseGroupedMoeV7(
    k: hi2_v7_loader.Hi2V7Kernels,
    w13_mats: []const hi2_v7_loader.Hi2V7Mat,
    w2_mats: []const hi2_v7_loader.Hi2V7Mat,
    w13_tbl_va: u64,
    w2_tbl_va: u64,
    hidden_size: u32,
    inter_size: u32,
) bool {
    if (w13_tbl_va == 0 or w2_tbl_va == 0) return false;
    if (k.moe_fwht_i8 == null or k.moe_gemv_pair == null or k.moe_gemv_pair_unrot128 == null) return false;
    if (w13_mats.len == 0 or w13_mats.len != w2_mats.len or w13_mats.len > 512) return false;
    if ((hidden_size & 127) != 0 or (inter_size & 127) != 0) return false;
    var owned_w13: usize = 0;
    for (w13_mats) |m| {
        if (m.desc_va == 0) {
            // Metal shaders do not skip zeroed EP entries yet; HIP kernels zero out_va and return.
            if (k.is_metal) return false;
            continue;
        }
        owned_w13 += 1;
        if (!hi2_v7_loader.isGpuDirectCodec(m.uniform_cid)) return false;
        if ((m.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0 or m.col_off != 0) return false;
        if (m.rot_in > 128 or m.rot_out != 1 or m.blk_k != 0) return false;
    }
    var owned_w2: usize = 0;
    for (w2_mats) |m| {
        if (m.desc_va == 0) {
            if (k.is_metal) return false;
            continue;
        }
        owned_w2 += 1;
        if (!hi2_v7_loader.isGpuDirectCodec(m.uniform_cid)) return false;
        if ((m.flags & abi.HIX2_HI2V7_FLAG_HAS_CB3) != 0 or m.col_off != 0) return false;
        if (m.rot_in > 128 or m.rot_out != 128 or m.blk_k != 0 or m.k_out != 0) return false;
        if ((m.flags & abi.HIX2_HI2V7_FLAG_OUTER_SVH) != 0 and m.post_unrot_scale_va == 0) return false;
    }
    return owned_w13 > 0 and owned_w2 > 0;
}

pub fn canUseGroupedMoeV7AllLayers(
    k: hi2_v7_loader.Hi2V7Kernels,
    w13_layers: anytype,
    w2_layers: anytype,
    w13_tbl_vas: []const u64,
    w2_tbl_vas: []const u64,
    hidden_size: u32,
    inter_size: u32,
) bool {
    if (w13_layers.len == 0 or w13_layers.len != w2_layers.len or
        w13_layers.len != w13_tbl_vas.len or w13_layers.len != w2_tbl_vas.len) return false;
    for (w13_layers, w2_layers, w13_tbl_vas, w2_tbl_vas) |w13, w2, t13, t2| {
        if (!canUseGroupedMoeV7(k, w13, w2, t13, t2, hidden_size, inter_size)) return false;
    }
    return true;
}

pub fn dispatchMoeExpertsV7Grouped(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: hi2_v7_loader.Hi2V7Kernels,
    softcap_swiglu_k: hal.KernelDesc,
    sort_tiles_1cta_k: ?hal.KernelDesc,
    w13_mats: []const hi2_v7_loader.Hi2V7Mat,
    w2_mats: []const hi2_v7_loader.Hi2V7Mat,
    w13_tbl_va: u64,
    w2_tbl_va: u64,
    m_tokens: u32,
    top_k: u32,
    hidden_size: u32,
    inter_size: u32,
    gate_cap: f32,
    up_cap: f32,
    ln2_va: u64,
    gu_va: u64,
    exp_outs_va: u64,
    sc: GroupedV7Scratch,
    first_opts: hal.DispatchOpts,
) !void {
    const n_exp: u32 = @intCast(w13_mats.len);
    const pairs: u32 = m_tokens * top_k;
    if (pairs == 0 or n_exp == 0) return;
    const pipe_opts = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
    const par_opts = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
    const k_fwht = k.moe_fwht_i8 orelse return error.MissingHi2V7Kernels;

    const hip_sorted_opt = planHipSortedMoeV7(k, w13_mats, w2_mats, m_tokens, top_k, hidden_size, inter_size, sc);
    if (hip_sorted_opt) |hp| {
        const spa = abi.Hix2Qwen4MoeSortParArgs{
            .router_ids_va = sc.rids_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .cta_hist_va = gu_va,
            .m_tokens = m_tokens,
            .top_k = top_k,
            .expert_mod = n_exp,
            .tile_bm = hp.tile_bm,
            .num_ctas_sort = hp.g_sort_par,
            .pad = hp.ep_bits,
        };
        try device.submitKernelEx(q, sc.moe_sort_hist_k.?, .{ hp.g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, first_opts);
        if (hp.ep_bits != 0) {
            const out_bytes: usize = @as(usize, pairs) * @as(usize, hidden_size) * @sizeOf(u16);
            try zeroGpuBytes(device, q, sc.zero_u32_k.?, exp_outs_va, out_bytes, sc.cu_count, par_opts);
        }
        try device.submitKernelEx(q, sc.moe_sort_scatter_k.?, .{ hp.g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, pipe_opts);

        if (hp.w13_has_k_out) {
            const fw13 = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
                .x_va = ln2_va,
                .expert_tbl_va = w13_tbl_va,
                .router_ids_va = sc.rids_va,
                .out_i8_va = sc.x_i8_va,
                .out_sc_va = sc.x_sc_va,
                .pairs = pairs,
                .x_src_div = top_k,
                .x_stride = hidden_size,
                .k_cols = hidden_size,
                .expert_mod = n_exp,
                .swiglu_mode = 0,
            };
            try device.submitKernelEx(q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null, par_opts);
        } else {
            try hi2_v7_loader.launchFwhtQuantI8WithColOff(
                device,
                q,
                k,
                ln2_va,
                0,
                sc.x_i8_va,
                sc.x_sc_va,
                m_tokens,
                hidden_size,
                hp.ref_rot_in,
                hp.ref_col_off,
                hp.ref_col_seed,
                par_opts,
            );
        }

        const k_w13_sorted = if (hp.use_wmma)
            (if (hp.tile_bm == 128) k.moe_gemm_sorted_wmma_bm128.? else if (hp.tile_bm == 64) k.moe_gemm_sorted_wmma_bm64.? else k.moe_gemm_sorted_wmma_bm32.?)
        else if (hp.tile_bm == 64)
            k.moe_gemm_sorted_sdot4_bm64_p3tri.?
        else if (hp.p3tri_w13_ok and k.moe_gemm_sorted_sdot4_bm32_p3tri != null)
            k.moe_gemm_sorted_sdot4_bm32_p3tri.?
        else
            k.moe_gemm_sorted_sdot4_bm32.?;
        const block_t: u32 = if (hp.use_wmma and hp.tile_bm >= 64) 512 else 256;
        const w13_mm = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeGemmArgs{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_raw_va = ln2_va,
            .expert_tbl_va = w13_tbl_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .out_va = gu_va,
            .pairs = pairs,
            .x_src_div = if (hp.w13_has_k_out) 1 else top_k,
            .out_stride = 2 * inter_size,
            .x_stride = hidden_size,
            .x_raw_stride = hidden_size,
            .expert_mod = n_exp,
            .flags = moeSortedW13Flags(hp.ep_bits, hp.w13_has_k_out, top_k),
            .r_total = 2 * inter_size,
        };
        try device.submitKernelEx(q, k_w13_sorted, .{ (2 * inter_size) / 128, hp.moe_grid_y, 1 }, .{ block_t, 1, 1 }, 0, std.mem.asBytes(&w13_mm), null, pipe_opts);
    } else {
        // 1. Batched w13 FWHT + int8 quant (swiglu_mode = 0).
        const fw13 = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
            .x_va = ln2_va,
            .expert_tbl_va = w13_tbl_va,
            .router_ids_va = sc.rids_va,
            .out_i8_va = sc.x_i8_va,
            .out_sc_va = sc.x_sc_va,
            .pairs = pairs,
            .x_src_div = top_k,
            .x_stride = hidden_size,
            .k_cols = hidden_size,
            .expert_mod = n_exp,
            .swiglu_mode = 0,
        };
        try device.submitKernelEx(q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null, first_opts);
    }

    const nax_codecs_ok: bool = blk: {
        if (!k.is_metal) break :blk false;
        for (w13_mats) |m| {
            if (m.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID) break :blk false;
        }
        for (w2_mats) |m| {
            if (m.uniform_cid == hi2_v7.V7_DRAFT_U2_CODE_ID) break :blk false;
        }
        break :blk true;
    };
    const use_bm64: bool = nax_codecs_ok and pairs >= n_exp * 24 and k.moe_gemm_nax_w13_bm64 != null and k.moe_gemm_nax_w2_unrot128_bm64 != null;
    const tile_bm: u32 = if (use_bm64) 64 else 16;
    const max_tiles: u32 = (pairs + tile_bm - 1) / tile_bm + n_exp;
    const use_nax_prefill: bool = nax_codecs_ok and pairs >= 64 and
        sort_tiles_1cta_k != null and
        k.moe_gemm_nax_w13 != null and
        k.moe_gemm_nax_w2_unrot128 != null and
        sc.sorted_ids_va != 0 and sc.cta_info_va != 0 and sc.num_ctas_va != 0 and
        sc.sorted_ids_bytes >= @as(usize, pairs) * @sizeOf(i32) and
        sc.cta_info_bytes >= @as(usize, max_tiles) * @sizeOf(abi.Hix2MoeCtaInfo);

    if (hip_sorted_opt != null) {
        // w13 sorted GEMM already submitted above.
    } else if (use_nax_prefill) {
        const sa = abi.Hix2MoeSortTilesArgs{
            .router_ids_va = sc.rids_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .m_tokens = m_tokens,
            .top_k = top_k,
            .expert_mod = n_exp,
            .tile_bm = tile_bm,
        };
        try device.submitKernelEx(q, sort_tiles_1cta_k.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, pipe_opts);

        const w13_nax = hi2_v7_loader.Hix2Qwen4Hi2V7MoeSortedArgs{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_raw_va = ln2_va,
            .expert_tbl_va = w13_tbl_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .out_va = gu_va,
            .pairs = pairs,
            .x_src_div = top_k,
            .out_stride = 2 * inter_size,
            .x_stride = hidden_size,
            .x_raw_stride = hidden_size,
            .expert_mod = n_exp,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
            .pad0 = 0,
        };
        if (use_bm64) {
            if (k.moe_gemm_nax_w13_bm64_bn128) |k_bn128| {
                try device.submitKernelEx(q, k_bn128, .{ (2 * inter_size) / 128, max_tiles, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_nax), null, pipe_opts);
            } else {
                try device.submitKernelEx(q, k.moe_gemm_nax_w13_bm64.?, .{ (2 * inter_size) / 64, max_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_nax), null, pipe_opts);
            }
        } else {
            try device.submitKernelEx(q, k.moe_gemm_nax_w13.?, .{ (2 * inter_size) / 32, max_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_nax), null, pipe_opts);
        }
    } else {
        const w13_gv = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeGemvArgs{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_raw_va = ln2_va,
            .expert_tbl_va = w13_tbl_va,
            .router_ids_va = sc.rids_va,
            .out_va = gu_va,
            .pairs = pairs,
            .x_src_div = top_k,
            .out_stride = 2 * inter_size,
            .x_stride = hidden_size,
            .x_raw_stride = hidden_size,
            .expert_mod = n_exp,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
            .pad0 = 0,
        };
        const w13_f32_ok: bool = blk: {
            if (!k.is_metal or k.moe_gemv_pair_f32 == null) break :blk false;
            for (w13_mats) |m13| {
                if (m13.desc_va == 0) continue;
                if ((m13.flags & abi.HIX2_HI2V7_FLAG_SOA) != 0 or m13.blk_k != 0) break :blk false;
                const c = m13.uniform_cid;
                if (!(c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk false;
            }
            break :blk true;
        };
        const p3tri_gemv_w13_ok: bool = blk: {
            if (k.is_metal or k.moe_gemv_pair_sk4_p3tri == null) break :blk false;
            for (w13_mats) |m13| {
                if (m13.desc_va == 0) continue;
                if (m13.blk_k != 0 and m13.exp_u4_va != 0) break :blk false;
                const c = m13.uniform_cid;
                if (!(c == 5 or c == 6 or c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk false;
            }
            break :blk true;
        };
        if (k.is_metal) {
            if (w13_f32_ok) {
                try device.submitKernelEx(q, k.moe_gemv_pair_f32.?, .{ (2 * inter_size) / 16, pairs, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&w13_gv), null, pipe_opts);
            } else {
                try device.submitKernelEx(q, k.moe_gemv_pair.?, .{ (2 * inter_size) / 64, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_gv), null, pipe_opts);
            }
        } else if (p3tri_gemv_w13_ok) {
            var all_plain8_w13 = true;
            for (w13_mats) |m13| {
                if (m13.desc_va == 0) continue;
                if (m13.uniform_cid != abi.HIX2_HI2V7_CID_PLAIN8) {
                    all_plain8_w13 = false;
                    break;
                }
            }
            const w13_grid_x: u32 = (2 * inter_size) / 16;
            const w13_use_sk1 = all_plain8_w13 and k.moe_gemv_pair_sk1_p3tri != null and
                sc.cu_count > 0 and @as(u64, w13_grid_x) * pairs >= @as(u64, sc.cu_count) * 4;
            const w13_k = if (w13_use_sk1) k.moe_gemv_pair_sk1_p3tri.? else k.moe_gemv_pair_sk4_p3tri.?;
            const w13_bx: u32 = if (w13_use_sk1) 32 else 128;
            try device.submitKernelEx(q, w13_k, .{ w13_grid_x, pairs, 1 }, .{ w13_bx, 1, 1 }, 0, std.mem.asBytes(&w13_gv), null, pipe_opts);
        } else if (k.moe_gemv_pair_sk4) |k_sk4| {
            try device.submitKernelEx(q, k_sk4, .{ (2 * inter_size) / 16, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_gv), null, pipe_opts);
        } else {
            try device.submitKernelEx(q, k.moe_gemv_pair.?, .{ (2 * inter_size) / 64, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&w13_gv), null, pipe_opts);
        }
    }

    // 2+3. Fused softcapped SwiGLU + optional inv_col_scale + FWHT-128 + int8 quant (zero DRAM round-trip).
    // Fallback to separate softcapped_swiglu_f16 + moe_fwht_i8 when kernel unavailable or inter > 4096.
    const can_fuse_sw_fw2: bool = !k.is_metal and
        sc.softcap_swiglu_fwht_k != null and
        inter_size > 0 and (inter_size & 127) == 0 and inter_size <= 4096;
    if (can_fuse_sw_fw2) {
        const swf_args = extern struct {
            gate_up_va: u64,
            expert_tbl_va: u64,
            router_ids_va: u64,
            out_i8_va: u64,
            out_sc_va: u64,
            n_rows: u32,
            inter_size: u32,
            expert_mod: u32,
            gate_cap: f32,
            up_cap: f32,
            pad0: u32 = 0,
        }{
            .gate_up_va = gu_va,
            .expert_tbl_va = w2_tbl_va,
            .router_ids_va = sc.rids_va,
            .out_i8_va = sc.x_i8_va,
            .out_sc_va = sc.x_sc_va,
            .n_rows = pairs,
            .inter_size = inter_size,
            .expert_mod = n_exp,
            .gate_cap = gate_cap,
            .up_cap = up_cap,
        };
        try device.submitKernelEx(q, sc.softcap_swiglu_fwht_k.?, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swf_args), null, pipe_opts);
    } else {
        // 2. Softcapped SwiGLU (Inkling-2 gate_cap=4, up_cap=25) -> [pairs, inter] FP16.
        const sw_args = extern struct {
            gate_up_va: u64,
            out_va: u64,
            n_rows: u32,
            inter_size: u32,
            gate_cap: f32,
            up_cap: f32,
        }{
            .gate_up_va = gu_va,
            .out_va = sc.swiglu_f16_va,
            .n_rows = pairs,
            .inter_size = inter_size,
            .gate_cap = gate_cap,
            .up_cap = up_cap,
        };
        const sw_elems: u64 = @as(u64, pairs) * @as(u64, inter_size);
        try device.submitKernelEx(q, softcap_swiglu_k, .{ @intCast((sw_elems + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, pipe_opts);

        // 3. Batched w2 FWHT + int8 quant (swiglu_mode = 0 on softcapped output).
        const fw2 = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeFwhtArgs{
            .x_va = sc.swiglu_f16_va,
            .expert_tbl_va = w2_tbl_va,
            .router_ids_va = sc.rids_va,
            .out_i8_va = sc.x_i8_va,
            .out_sc_va = sc.x_sc_va,
            .pairs = pairs,
            .x_src_div = 1,
            .x_stride = inter_size,
            .k_cols = inter_size,
            .expert_mod = n_exp,
            .swiglu_mode = 0,
        };
        try device.submitKernelEx(q, k_fwht, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, pipe_opts);
    }

    // 4. Batched w2 GEMM/GEMV + fused in-register FWHT-128 unrotation.
    if (hip_sorted_opt) |hp| {
        const k_w2_sorted = if (hp.use_wmma)
            (if (hp.tile_bm == 128) k.moe_gemm_sorted_wmma_bm128_unrot128.? else if (hp.tile_bm == 64) k.moe_gemm_sorted_wmma_bm64_unrot128.? else k.moe_gemm_sorted_wmma_bm32_unrot128.?)
        else if (hp.tile_bm == 64)
            k.moe_gemm_sorted_sdot4_bm64_unrot128_p3tri.?
        else if (hp.p3tri_w2_ok and k.moe_gemm_sorted_sdot4_bm32_unrot128_p3tri != null)
            k.moe_gemm_sorted_sdot4_bm32_unrot128_p3tri.?
        else
            k.moe_gemm_sorted_sdot4_bm32_unrot128.?;
        const block_t: u32 = if (hp.use_wmma and hp.tile_bm >= 64) 512 else 256;
        const w2_mm = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeGemmArgs{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_raw_va = 0,
            .expert_tbl_va = w2_tbl_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .out_va = exp_outs_va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = hidden_size,
            .x_stride = inter_size,
            .x_raw_stride = 0,
            .expert_mod = n_exp,
            .flags = hp.ep_bits,
            .r_total = hidden_size,
        };
        try device.submitKernelEx(q, k_w2_sorted, .{ hidden_size / 128, hp.moe_grid_y, 1 }, .{ block_t, 1, 1 }, 0, std.mem.asBytes(&w2_mm), null, pipe_opts);
    } else if (use_nax_prefill) {
        const w2_nax = hi2_v7_loader.Hix2Qwen4Hi2V7MoeSortedArgs{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_raw_va = 0,
            .expert_tbl_va = w2_tbl_va,
            .sorted_ids_va = sc.sorted_ids_va,
            .cta_info_va = sc.cta_info_va,
            .num_ctas_va = sc.num_ctas_va,
            .out_va = exp_outs_va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = hidden_size,
            .x_stride = inter_size,
            .x_raw_stride = 0,
            .expert_mod = n_exp,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
            .pad0 = 0,
        };
        const w2_kern = if (use_bm64) k.moe_gemm_nax_w2_unrot128_bm64.? else k.moe_gemm_nax_w2_unrot128.?;
        const w2_threads: u32 = if (use_bm64) 256 else 128;
        try device.submitKernelEx(q, w2_kern, .{ hidden_size / 128, max_tiles, 1 }, .{ w2_threads, 1, 1 }, 0, std.mem.asBytes(&w2_nax), null, pipe_opts);
    } else {
        const w2_gv = qwen4_v7_moe_abi.Hix2Qwen4Hi2V7MoeGemvArgs{
            .x_i8_va = sc.x_i8_va,
            .x_sc_va = sc.x_sc_va,
            .x_raw_va = 0,
            .expert_tbl_va = w2_tbl_va,
            .router_ids_va = sc.rids_va,
            .out_va = exp_outs_va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = hidden_size,
            .x_stride = inter_size,
            .x_raw_stride = 0,
            .expert_mod = n_exp,
            .flags = abi.HIX2_HI2V7_USE_SLC_BIT,
            .pad0 = 0,
        };
        // hix2_qwen4_hi2v7_moe_gemv_pair_unrot128 requires block = 8 * sk * 32 (sk >= 1 => >= 256);
        // Metal uses block=512 (sk=2), HIP uses block=1024 (sk=4) matching qwen4.
        const p3tri_gemv_w2_ok: bool = blk: {
            if (k.is_metal or k.moe_gemv_pair_unrot128_p3tri == null) break :blk false;
            for (w2_mats) |m2| {
                if (m2.desc_va == 0) continue;
                if (m2.blk_k != 0 and m2.exp_u4_va != 0) break :blk false;
                const c = m2.uniform_cid;
                if (!(c == 5 or c == 6 or c == 9 or c == 10 or c == 17 or c == 18 or c == 38 or c == abi.HIX2_HI2V7_CID_PLAIN8)) break :blk false;
            }
            break :blk true;
        };
        const w2_grid_x: u32 = hidden_size / 128;
        const w2_use_sk1 = p3tri_gemv_w2_ok and k.moe_gemv_pair_unrot128_p3tri_sk1 != null and
            sc.cu_count > 0 and @as(u64, w2_grid_x) * pairs >= @as(u64, sc.cu_count) * 4;
        const w2_kern = if (w2_use_sk1)
            k.moe_gemv_pair_unrot128_p3tri_sk1.?
        else if (p3tri_gemv_w2_ok)
            k.moe_gemv_pair_unrot128_p3tri.?
        else
            k.moe_gemv_pair_unrot128.?;
        const w2_block_x: u32 = if (w2_use_sk1) 256 else if (k.is_metal) 512 else 1024;
        try device.submitKernelEx(q, w2_kern, .{ w2_grid_x, pairs, 1 }, .{ w2_block_x, 1, 1 }, 0, std.mem.asBytes(&w2_gv), null, pipe_opts);
    }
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

fn convertTensorToF16BytesLocal(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]align(64) u8 {
    const raw = sf.tensorBytes(tm);
    return convertBytesToF16Alloc(allocator, tm.dtype, raw);
}

fn convertTensorToF32BytesLocal(allocator: std.mem.Allocator, sf: *const st.SafetensorsFile, tm: *const st.TensorMeta) ![]align(64) u8 {
    const raw = sf.tensorBytes(tm);
    return convertBytesToF32Alloc(allocator, tm.dtype, raw);
}

pub fn convertBytesToF32Alloc(allocator: std.mem.Allocator, dt: st.DType, raw: []const u8) ![]align(64) u8 {
    switch (dt) {
        .f32 => {
            if ((raw.len % 4) != 0) return error.InvalidHi2V7DType;
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), raw.len);
            @memcpy(out, raw);
            return out;
        },
        .f16 => {
            if ((raw.len % 2) != 0) return error.InvalidHi2V7DType;
            const n = raw.len / 2;
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 4);
            errdefer allocator.free(out);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
                std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(fv), .little);
            }
            return out;
        },
        .bf16 => {
            if ((raw.len % 2) != 0) return error.InvalidHi2V7DType;
            const n = raw.len / 2;
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 4);
            errdefer allocator.free(out);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                std.mem.writeInt(u32, out[i * 4 ..][0..4], @as(u32, bits) << 16, .little);
            }
            return out;
        },
        else => return error.InvalidHi2V7DType,
    }
}

pub fn convertBytesToF16Alloc(allocator: std.mem.Allocator, dt: st.DType, raw: []const u8) ![]align(64) u8 {
    switch (dt) {
        .f16 => {
            if ((raw.len % 2) != 0) return error.InvalidHi2V7DType;
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), raw.len);
            @memcpy(out, raw);
            return out;
        },
        .bf16 => {
            if ((raw.len % 2) != 0) return error.InvalidHi2V7DType;
            const n = raw.len / 2;
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
            errdefer allocator.free(out);
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
                const f16_bits = util.common.f64ToF16Bits(util.common.bf16BitsToF64(bits));
                std.mem.writeInt(u16, out[i * 2 ..][0..2], f16_bits, .little);
            }
            return out;
        },
        .f32 => {
            if ((raw.len % 4) != 0) return error.InvalidHi2V7DType;
            const n = raw.len / 4;
            const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), n * 2);
            errdefer allocator.free(out);
            for (0..n) |i| {
                const fv: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                const f16_bits = util.common.f64ToF16Bits(@floatCast(fv));
                std.mem.writeInt(u16, out[i * 2 ..][0..2], f16_bits, .little);
            }
            return out;
        },
        else => return error.InvalidHi2V7DType,
    }
}

/// Losslessly decodes a single-slice `plain8` (`cid = 23`) `HI2BLOB7` container back into
/// an unrotated row-major FP16 matrix `[expect_rows, expect_cols]` (inverting `row_scale`,
/// column FWHT `rot_in`, and column Rademacher sign `col_seed`).
pub fn dequantPlain8BlobToF16(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    expect_rows: usize,
    expect_cols: usize,
) ![]align(64) u8 {
    return dequantPlain8BlobToF16Named(allocator, blob_bytes, expect_rows, expect_cols, "<plain8_blob>");
}

fn dequantPlain8BlobToF16Named(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    expect_rows: usize,
    expect_cols: usize,
    name: []const u8,
) ![]align(64) u8 {
    const view = try hi2_v7.parseBlob(blob_bytes);
    if (view.hdr.num_slices != 1) return error.UnsupportedHi2V7Slices;
    if (view.hdr.uniform_cid != 23) return error.InvalidPlain8CodecId;
    if (view.hdr.rot_out != 1) return error.UnsupportedHi2V7Rotation;
    const rows: usize = view.hdr.r_slice;
    const cols: usize = view.hdr.k_pad;
    if (cols != expect_cols or rows < expect_rows) {
        return failShapeMismatchDetail(name, "expected rows>={d} cols={d}, got rows={d} cols={d}", .{ expect_rows, expect_cols, rows, cols });
    }

    const i8_buf = try allocator.alloc(i8, rows * cols);
    defer allocator.free(i8_buf);
    try hi2_v7.decodeSliceToI8(
        view.hdr.uniform_cid,
        view.isSoa(),
        view.codes,
        view.hdr.r_slice,
        view.hdr.k_pad,
        null,
        null,
        null,
        true,
        i8_buf,
    );

    const row_f64 = try allocator.alloc(f64, cols);
    defer allocator.free(row_f64);
    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), expect_rows * cols * @sizeOf(u16));
    errdefer allocator.free(out);
    const out_u16 = std.mem.bytesAsSlice(u16, out);

    for (0..expect_rows) |r| {
        const rs: f64 = @floatCast(view.row_scale[r]);
        const src_row = i8_buf[r * cols ..][0..cols];
        for (0..cols) |c| {
            row_f64[c] = @as(f64, @floatFromInt(src_row[c])) * rs;
        }
        fwht_host.fwhtBlocksInplaceF64(row_f64, view.hdr.rot_in);
        for (0..cols) |c| {
            const val = row_f64[c] * fwht_host.pwSgnF64(@intCast(c), view.hdr.col_seed);
            out_u16[r * cols + c] = util.common.f64ToF16Bits(val);
        }
    }
    return out;
}

pub fn resolveEntry(stream: *const hix2pack.Hix2PackStream, candidates: []const []const u8) ?*const hix2pack.Hix2PackEntry {
    for (candidates) |name| {
        if (stream.getEntry(name)) |e| return e;
    }
    return null;
}

pub fn resolveStaticEntry(
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alts: []const []const u8,
) ?*const hix2pack.Hix2PackEntry {
    if (stream.getEntry(primary)) |e| return e;
    if (!is_v7) return null;
    return resolveEntry(stream, alts);
}

pub fn readStaticAsF32(
    allocator: std.mem.Allocator,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alts: []const []const u8,
) ![]align(64) u8 {
    const entry = resolveStaticEntry(stream, is_v7, primary, alts) orelse return error.MissingEntry;
    const raw = try stream.readEntryAlloc(allocator, entry.name);
    if (!is_v7 and entry.dtype == .f32) return raw;
    defer allocator.free(raw);
    return convertBytesToF32Alloc(allocator, entry.dtype, raw);
}

pub fn readStaticAsF16(
    allocator: std.mem.Allocator,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alts: []const []const u8,
    blob_alts: []const []const u8,
    expect_rows: usize,
    expect_cols: usize,
) ![]align(64) u8 {
    if (stream.getEntry(primary)) |entry| {
        const raw = try stream.readEntryAlloc(allocator, entry.name);
        if (!is_v7 or entry.dtype == .f16) return raw;
        defer allocator.free(raw);
        return convertBytesToF16Alloc(allocator, entry.dtype, raw);
    }
    if (!is_v7) return error.MissingEntry;
    if (resolveEntry(stream, blob_alts)) |be| {
        const blob = try stream.readEntryAlloc(allocator, be.name);
        defer allocator.free(blob);
        return dequantPlain8BlobToF16Named(allocator, blob, expect_rows, expect_cols, be.name);
    }
    const entry = resolveEntry(stream, alts) orelse return error.MissingEntry;
    const raw = try stream.readEntryAlloc(allocator, entry.name);
    if (entry.dtype == .f16) return raw;
    defer allocator.free(raw);
    return convertBytesToF16Alloc(allocator, entry.dtype, raw);
}

pub fn readStaticStackedAsF32(
    allocator: std.mem.Allocator,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alt_groups: []const []const []const u8,
) ![]align(64) u8 {
    if (stream.getEntry(primary)) |entry| {
        const raw = try stream.readEntryAlloc(allocator, entry.name);
        if (!is_v7 and entry.dtype == .f32) return raw;
        defer allocator.free(raw);
        return convertBytesToF32Alloc(allocator, entry.dtype, raw);
    }
    if (!is_v7) return error.MissingEntry;
    for (alt_groups) |grp| {
        var all_present = true;
        for (grp) |name| {
            if (stream.getEntry(name) == null) {
                all_present = false;
                break;
            }
        }
        if (!all_present) continue;
        var chunks = try allocator.alloc([]align(64) u8, grp.len);
        var inited: usize = 0;
        defer {
            for (0..inited) |i| allocator.free(chunks[i]);
            allocator.free(chunks);
        }
        var tot: usize = 0;
        for (grp, 0..) |name, i| {
            const entry = stream.getEntry(name).?;
            const raw = try stream.readEntryAlloc(allocator, name);
            defer allocator.free(raw);
            chunks[i] = try convertBytesToF32Alloc(allocator, entry.dtype, raw);
            inited = i + 1;
            tot += chunks[i].len;
        }
        const joined = try allocator.alignedAlloc(u8, .fromByteUnits(64), tot);
        var off: usize = 0;
        for (chunks) |c| {
            @memcpy(joined[off..][0..c.len], c);
            off += c.len;
        }
        return joined;
    }
    return error.MissingEntry;
}

pub fn readStaticStackedAsF16(
    allocator: std.mem.Allocator,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alt_groups: []const []const []const u8,
    per_rows: usize,
    cols: usize,
) ![]align(64) u8 {
    if (stream.getEntry(primary)) |entry| {
        const raw = try stream.readEntryAlloc(allocator, entry.name);
        if (!is_v7 or entry.dtype == .f16) return raw;
        defer allocator.free(raw);
        return convertBytesToF16Alloc(allocator, entry.dtype, raw);
    }
    if (!is_v7) return error.MissingEntry;
    for (alt_groups) |grp| {
        var all_present = true;
        for (grp) |name| {
            if (stream.getEntry(name) == null) {
                all_present = false;
                break;
            }
        }
        if (!all_present) continue;
        var chunks = try allocator.alloc([]align(64) u8, grp.len);
        var inited: usize = 0;
        defer {
            for (0..inited) |i| allocator.free(chunks[i]);
            allocator.free(chunks);
        }
        var tot: usize = 0;
        for (grp, 0..) |name, i| {
            const entry = stream.getEntry(name).?;
            const raw = try stream.readEntryAlloc(allocator, name);
            defer allocator.free(raw);
            chunks[i] = if (std.mem.endsWith(u8, name, ".hi2v7blob"))
                try dequantPlain8BlobToF16Named(allocator, raw, per_rows, cols, name)
            else
                try convertBytesToF16Alloc(allocator, entry.dtype, raw);
            inited = i + 1;
            tot += chunks[i].len;
        }
        const joined = try allocator.alignedAlloc(u8, .fromByteUnits(64), tot);
        var off: usize = 0;
        for (chunks) |c| {
            @memcpy(joined[off..][0..c.len], c);
            off += c.len;
        }
        return joined;
    }
    return error.MissingEntry;
}

pub fn readStaticRelProjTransposedF16(
    allocator: std.mem.Allocator,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alts: []const []const u8,
    d_rel: usize,
    rel_extent: usize,
) ![]align(64) u8 {
    if (stream.getEntry(primary)) |entry| {
        const raw = try stream.readEntryAlloc(allocator, entry.name);
        if (!is_v7 or entry.dtype == .f16) return raw;
        defer allocator.free(raw);
        return convertBytesToF16Alloc(allocator, entry.dtype, raw);
    }
    if (!is_v7) return error.MissingEntry;
    const entry = resolveEntry(stream, alts) orelse return error.MissingEntry;
    const raw = try stream.readEntryAlloc(allocator, entry.name);
    defer allocator.free(raw);
    const f16_bytes = try convertBytesToF16Alloc(allocator, entry.dtype, raw);
    defer allocator.free(f16_bytes);
    const src = std.mem.bytesAsSlice(u16, f16_bytes);
    if (src.len != d_rel * rel_extent) {
        return failShapeMismatchDetail(entry.name, "expected {d}x{d} ({d} elems), got {d}", .{ d_rel, rel_extent, d_rel * rel_extent, src.len });
    }
    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), rel_extent * d_rel * @sizeOf(u16));
    const dst = std.mem.bytesAsSlice(u16, out);
    for (0..d_rel) |r_i| {
        for (0..rel_extent) |c_i| {
            dst[c_i * d_rel + r_i] = src[r_i * rel_extent + c_i];
        }
    }
    return out;
}

pub const DenseDecodedBytes = struct {
    rows: usize,
    cols: usize,
    fp16_bytes: usize,
    i8_bytes: usize,
};

/// Computes the exact VRAM arena reservation needed to decode a dense `.hi2v7blob`
/// entry into row-major FP16 plus its sym-I8 shadow (`weights` + `f32` row scales),
/// reading only the 128-byte `Hi2V7BlobHeader` from the pack stream.
pub fn denseHi2V7DecodedBytes(
    stream: *const hix2pack.Hix2PackStream,
    e: *const hix2pack.Hix2PackEntry,
) !DenseDecodedBytes {
    var hdr_buf: [@sizeOf(hi2_v7.Hi2V7BlobHeader)]u8 = undefined;
    try stream.readEntryRange(e, 0, &hdr_buf);
    var hdr: hi2_v7.Hi2V7BlobHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    _ = try hi2_v7.validateBlobHeader(&hdr);
    const rows: usize = hdr.r_slice;
    const cols: usize = hdr.k_pad;
    const elems = try std.math.mul(usize, rows, cols);
    const f16_raw = try std.math.mul(usize, elems, @sizeOf(u16));
    const rs_raw = try std.math.mul(usize, rows, @sizeOf(f32));
    return .{
        .rows = rows,
        .cols = cols,
        .fp16_bytes = std.mem.alignForward(usize, f16_raw, 64) + 128,
        .i8_bytes = std.mem.alignForward(usize, elems, 64) + std.mem.alignForward(usize, rs_raw, 64) + 128,
    };
}

pub fn staticRowCount(
    allocator: std.mem.Allocator,
    stream: *const hix2pack.Hix2PackStream,
    is_v7: bool,
    primary: []const u8,
    alts: []const []const u8,
    blob_alts: []const []const u8,
) !u32 {
    if (resolveStaticEntry(stream, is_v7, primary, alts)) |e| {
        if (e.ndim == 0) return failShapeMismatchDetail(e.name, "expected ndim>=1, got 0", .{});
        return @intCast(e.shape[0]);
    }
    if (is_v7) {
        if (resolveEntry(stream, blob_alts)) |be| {
            const blob = try stream.readEntryAlloc(allocator, be.name);
            defer allocator.free(blob);
            const view = try hi2_v7.parseBlob(blob);
            return view.hdr.r_slice;
        }
    }
    return error.MissingEntry;
}

fn planInkling2Vision(
    allocator: std.mem.Allocator,
    specs: *std.ArrayList(model_pack.PlanSpec),
    sf: *const st.SafetensorsFile,
    mc: model_config.ModelConfig,
) !void {
    if (sf.getTensor("vis.patch_w") != null) {
        return planCompanionShard(allocator, specs, sf, "vis.");
    }
    if (sf.getTensor("model.visual.backbone.embeddings.patch_embedding.weight") == null) {
        return error.IncompleteVisionShard;
    }

    const H: usize = @intCast(mc.hidden_size);
    const vd: usize = @intCast(mc.vis_hidden_size);
    const vm: usize = @intCast(mc.vis_projection_hidden_dim);
    const vis_layers: usize = @intCast(mc.vis_num_hidden_layers);
    const vis_pos_len: usize = @as(usize, mc.vis_posemb_grid_size) * @as(usize, mc.vis_posemb_grid_size);
    const vis_merge_sq: usize = @as(usize, mc.vis_adapter_merge_size) * @as(usize, mc.vis_adapter_merge_size);
    const vis_patch_raw: usize = 3 * @as(usize, mc.vis_native_patch_size) * @as(usize, mc.vis_native_patch_size);
    const vis_patch_cols: usize = ((vis_patch_raw + 63) / 64) * 64;

    var sbuf: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;
    const req = struct {
        fn check(vsf: *const st.SafetensorsFile, name: []const u8) !void {
            if (vsf.getTensor(name) == null) return error.MissingVisionTensor;
        }
    }.check;

    try req(sf, "model.visual.backbone.embeddings.patch_embedding.weight");
    try req(sf, "model.visual.backbone.embeddings.position_embedding");
    try req(sf, "model.visual.backbone.embeddings.class_embedding");
    try req(sf, "model.visual.backbone.embeddings.cls_position_embedding");
    try req(sf, "model.visual.backbone.ln_pre.weight");
    try req(sf, "model.visual.backbone.ln_pre.bias");
    try req(sf, "model.visual.proj_in.weight");
    try req(sf, "model.visual.proj_out.weight");

    try model_pack.pushPlanSpec(allocator, specs, "vis.patch_w", .f16, &.{ vd, vis_patch_cols });
    try model_pack.pushPlanSpec(allocator, specs, "vis.pos_emb", .f32, &.{ vis_pos_len, vd });
    try model_pack.pushPlanSpec(allocator, specs, "vis.cls", .f32, &.{vd});
    try model_pack.pushPlanSpec(allocator, specs, "vis.ln_pre_w", .f32, &.{vd});
    try model_pack.pushPlanSpec(allocator, specs, "vis.ln_pre_b", .f32, &.{vd});
    try model_pack.pushPlanSpec(allocator, specs, "vis.proj_in_w", .f16, &.{ vm, vis_merge_sq * vd });
    try model_pack.pushPlanSpec(allocator, specs, "vis.proj_out_w", .f16, &.{ H, vm });

    for (0..vis_layers) |vl| {
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.ln_1.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.ln_1.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.ls_1.gamma", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.ln_2.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.ln_2.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{vl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "model.visual.backbone.layers.{d}.ls_2.gamma", .{vl}));

        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_w", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_b", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_w", .{vl}), .f16, &.{ 3 * vd, vd });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_b", .{vl}), .f32, &.{3 * vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_w", .{vl}), .f16, &.{ vd, vd });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_b", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls1_gamma", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_w", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_b", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_w", .{vl}), .f16, &.{ vm, vd });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_b", .{vl}), .f32, &.{vm});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_w", .{vl}), .f16, &.{ vd, vm });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_b", .{vl}), .f32, &.{vd});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls2_gamma", .{vl}), .f32, &.{vd});
    }
}

fn writeInkling2Vision(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    sf: *const st.SafetensorsFile,
    mc: model_config.ModelConfig,
) !void {
    if (sf.getTensor("vis.patch_w") != null) {
        return writeCompanionShard(sw, sf, "vis.");
    }
    if (sf.getTensor("model.visual.backbone.embeddings.patch_embedding.weight") == null) {
        return error.IncompleteVisionShard;
    }

    const H: usize = @intCast(mc.hidden_size);
    const vd: usize = @intCast(mc.vis_hidden_size);
    const vm: usize = @intCast(mc.vis_projection_hidden_dim);
    const vis_layers: usize = @intCast(mc.vis_num_hidden_layers);
    const vis_pos_len: usize = @as(usize, mc.vis_posemb_grid_size) * @as(usize, mc.vis_posemb_grid_size);
    const vis_merge_sq: usize = @as(usize, mc.vis_adapter_merge_size) * @as(usize, mc.vis_adapter_merge_size);
    const vis_patch_raw: usize = 3 * @as(usize, mc.vis_native_patch_size) * @as(usize, mc.vis_native_patch_size);
    const vis_patch_cols: usize = ((vis_patch_raw + 63) / 64) * 64;

    const writeConv = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, vsf: *const st.SafetensorsFile, src_k: []const u8, dst_k: []const u8, dt: st.DType, expect_elems: usize) !void {
            const tm = vsf.getTensor(src_k) orelse return error.MissingVisionTensor;
            if (tm.numel() != expect_elems) return failShapeMismatch(src_k, expect_elems, tm.numel());
            const b = if (dt == .f16) try convertTensorToF16BytesLocal(al, vsf, tm) else try convertTensorToF32BytesLocal(al, vsf, tm);
            defer al.free(b);
            try writer.writeNextEntry(dst_k, b);
        }
    }.go;

    const writeStacked = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, vsf: *const st.SafetensorsFile, src_keys: []const []const u8, dst_k: []const u8, dt: st.DType, expect_each: usize) !void {
            var chunks = try al.alloc([]align(64) u8, src_keys.len);
            var inited: usize = 0;
            defer {
                for (0..inited) |i| al.free(chunks[i]);
                al.free(chunks);
            }
            var tot: usize = 0;
            for (src_keys, 0..) |sk, i| {
                const tm = vsf.getTensor(sk) orelse return error.MissingVisionTensor;
                if (tm.numel() != expect_each) return failShapeMismatch(sk, expect_each, tm.numel());
                chunks[i] = if (dt == .f16) try convertTensorToF16BytesLocal(al, vsf, tm) else try convertTensorToF32BytesLocal(al, vsf, tm);
                inited = i + 1;
                tot += chunks[i].len;
            }
            const joined = try al.alloc(u8, tot);
            defer al.free(joined);
            var off: usize = 0;
            for (chunks) |c| {
                @memcpy(joined[off..][0..c.len], c);
                off += c.len;
            }
            try writer.writeNextEntry(dst_k, joined);
        }
    }.go;

    {
        const pw_tm = sf.getTensor("model.visual.backbone.embeddings.patch_embedding.weight") orelse return error.MissingVisionTensor;
        if (pw_tm.numel() != vd * vis_patch_raw) return failShapeMismatch("model.visual.backbone.embeddings.patch_embedding.weight", vd * vis_patch_raw, pw_tm.numel());
        const pw_raw = try convertTensorToF16BytesLocal(allocator, sf, pw_tm);
        defer allocator.free(pw_raw);
        const pw_src = std.mem.bytesAsSlice(u16, pw_raw);
        const pw_pad = try allocator.alloc(u16, vd * vis_patch_cols);
        defer allocator.free(pw_pad);
        @memset(pw_pad, 0);
        for (0..vd) |r_i| {
            @memcpy(pw_pad[r_i * vis_patch_cols ..][0..vis_patch_raw], pw_src[r_i * vis_patch_raw ..][0..vis_patch_raw]);
        }
        try sw.writeNextEntry("vis.patch_w", std.mem.sliceAsBytes(pw_pad));
    }
    try writeConv(allocator, sw, sf, "model.visual.backbone.embeddings.position_embedding", "vis.pos_emb", .f32, vis_pos_len * vd);
    {
        const ce_tm = sf.getTensor("model.visual.backbone.embeddings.class_embedding") orelse return error.MissingVisionTensor;
        const cp_tm = sf.getTensor("model.visual.backbone.embeddings.cls_position_embedding") orelse return error.MissingVisionTensor;
        if (ce_tm.numel() != vd) return failShapeMismatch("model.visual.backbone.embeddings.class_embedding", vd, ce_tm.numel());
        if (cp_tm.numel() != vd) return failShapeMismatch("model.visual.backbone.embeddings.cls_position_embedding", vd, cp_tm.numel());
        const ce = try convertTensorToF32Local(allocator, sf, ce_tm);
        defer allocator.free(ce);
        const cp = try convertTensorToF32Local(allocator, sf, cp_tm);
        defer allocator.free(cp);
        const cls_out = try allocator.alloc(f32, vd);
        defer allocator.free(cls_out);
        for (0..vd) |i| cls_out[i] = ce[i] + cp[i];
        try sw.writeNextEntry("vis.cls", std.mem.sliceAsBytes(cls_out));
    }
    try writeConv(allocator, sw, sf, "model.visual.backbone.ln_pre.weight", "vis.ln_pre_w", .f32, vd);
    try writeConv(allocator, sw, sf, "model.visual.backbone.ln_pre.bias", "vis.ln_pre_b", .f32, vd);
    try writeConv(allocator, sw, sf, "model.visual.proj_in.weight", "vis.proj_in_w", .f16, vm * vis_merge_sq * vd);
    try writeConv(allocator, sw, sf, "model.visual.proj_out.weight", "vis.proj_out_w", .f16, H * vm);

    var sbuf0: [256]u8 = undefined;
    var sbuf1: [256]u8 = undefined;
    var sbuf2: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;
    for (0..vis_layers) |vl| {
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_1.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_w", .{vl}), .f32, vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_1.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_b", .{vl}), .f32, vd);
        {
            const ks = [_][]const u8{
                try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{vl}),
                try std.fmt.bufPrint(&sbuf1, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{vl}),
                try std.fmt.bufPrint(&sbuf2, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{vl}),
            };
            try writeStacked(allocator, sw, sf, &ks, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_w", .{vl}), .f16, vd * vd);
        }
        {
            const ks = [_][]const u8{
                try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{vl}),
                try std.fmt.bufPrint(&sbuf1, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{vl}),
                try std.fmt.bufPrint(&sbuf2, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{vl}),
            };
            try writeStacked(allocator, sw, sf, &ks, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_b", .{vl}), .f32, vd);
        }
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_w", .{vl}), .f16, vd * vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_b", .{vl}), .f32, vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ls_1.gamma", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls1_gamma", .{vl}), .f32, vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_2.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_w", .{vl}), .f32, vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_2.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_b", .{vl}), .f32, vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_w", .{vl}), .f16, vm * vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_b", .{vl}), .f32, vm);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_w", .{vl}), .f16, vd * vm);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_b", .{vl}), .f32, vd);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ls_2.gamma", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls2_gamma", .{vl}), .f32, vd);
    }
}

const DEFAULT_DRAFT_VOCAB_SIZE: usize = 32_768;

fn computeHotVocabIdsLocal(
    allocator: std.mem.Allocator,
    w1_f16: []const u16,
    cols: usize,
    vocab_size: usize,
    max_hot: usize,
) ![]u32 {
    if (cols == 0 or max_hot == 0) return error.InvalidArgument;
    const total_rows = w1_f16.len / cols;
    const n_rows = @min(total_rows, vocab_size);
    if (n_rows == 0) return error.InvalidArgument;
    const keep_n = @min(n_rows, max_hot);

    const ScoreIdx = struct { score: f64, tok: u32 };
    const scores = try allocator.alloc(ScoreIdx, n_rows);
    defer allocator.free(scores);
    for (0..n_rows) |r| {
        const row = w1_f16[r * cols ..][0..cols];
        var sum_sq: f64 = 0.0;
        for (row) |bits| {
            const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
            const fd: f64 = @floatCast(fv);
            sum_sq += fd * fd;
        }
        scores[r] = .{ .score = sum_sq, .tok = @intCast(r) };
    }
    std.mem.sort(ScoreIdx, scores, {}, struct {
        fn lessThan(_: void, a: ScoreIdx, b: ScoreIdx) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.tok < b.tok;
        }
    }.lessThan);
    const out = try allocator.alloc(u32, keep_n);
    errdefer allocator.free(out);
    for (0..keep_n) |i| out[i] = scores[i].tok;
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return out;
}

fn planInkling2Mtp(
    allocator: std.mem.Allocator,
    specs: *std.ArrayList(model_pack.PlanSpec),
    sf: *const st.SafetensorsFile,
    mc: model_config.ModelConfig,
) !void {
    if (sf.getTensor("mtp.w1") != null) {
        return planCompanionShard(allocator, specs, sf, "mtp.");
    }
    const w1_tm = sf.getTensor("markov_head.markov_w1.weight") orelse return error.IncompleteMtpShard;
    if (w1_tm.shapeSlice().len < 2) return failShapeMismatchDetail("markov_head.markov_w1.weight", "expected ndim>=2, got {d}", .{w1_tm.shapeSlice().len});

    const mr: usize = @intCast(mc.mtp_markov_rank);
    const mi: usize = @intCast(mc.mtp_intermediate_size);
    const mtp_layers: usize = @intCast(mc.mtp_num_hidden_layers);
    const mtp_d: usize = @intCast(mc.mtp_head_dim);
    const mtp_q_ch: usize = @as(usize, mc.mtp_num_attention_heads) * mtp_d;
    const mtp_kv_ch: usize = @as(usize, mc.mtp_num_key_value_heads) * mtp_d;
    const mtp_h: usize = @intCast(mc.mtp_hidden_size);
    const w1_rows: usize = @intCast(w1_tm.shapeSlice()[0]);
    const w1_cols: usize = @intCast(w1_tm.shapeSlice()[1]);
    if (w1_cols != mr) return failShapeMismatch("markov_head.markov_w1.weight[1]", mr, w1_cols);
    const draft_k: usize = @min(@min(@as(usize, mc.vocab_size), w1_rows), DEFAULT_DRAFT_VOCAB_SIZE);

    var sbuf: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;
    const req = struct {
        fn check(msf: *const st.SafetensorsFile, name: []const u8) !void {
            if (msf.getTensor(name) == null) return error.MissingMtpTensor;
        }
    }.check;

    try req(sf, "fuse_weight");
    try req(sf, "markov_head.dflare_norm.weight");
    try req(sf, "mask_embed");
    try req(sf, "norm.weight");
    try req(sf, "markov_head.rnn_proj.weight");
    try req(sf, "markov_head.rnn_proj.bias");
    try req(sf, "markov_head.hidden_out.weight");
    try req(sf, "markov_head.hidden_out.bias");

    try model_pack.pushPlanSpec(allocator, specs, "mtp.fuse_weight", .f32, &.{ 4, 4 });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.dflare_backbone_w", .f16, &.{ mtp_layers, mtp_h });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.dflare_markov_w", .f16, &.{mtp_h});
    try model_pack.pushPlanSpec(allocator, specs, "mtp.mask_embed", .f16, &.{mtp_h});
    try model_pack.pushPlanSpec(allocator, specs, "mtp.norm_w", .f16, &.{mtp_h});
    try model_pack.pushPlanSpec(allocator, specs, "mtp.w1", .f16, &.{ w1_rows, mr });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.draft_vocab_ids", .u32, &.{draft_k});
    try model_pack.pushPlanSpec(allocator, specs, "mtp.rnn_wt", .f16, &.{ 2 * mr, 3 * mr });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.rnn_wh", .f16, &.{ 3 * mr, mtp_h });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.rnn_wf", .f16, &.{ 3 * mr, mtp_h });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.rnn_bias", .f32, &.{3 * mr});
    try model_pack.pushPlanSpec(allocator, specs, "mtp.hidden_out_w", .f16, &.{ mtp_h, mr });
    try model_pack.pushPlanSpec(allocator, specs, "mtp.hidden_out_b", .f32, &.{mtp_h});

    for (0..mtp_layers) |dl| {
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.dflare_norm.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.input_layernorm.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.post_attention_layernorm.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.q_proj.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.k_proj.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.v_proj.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.k_proj_ctx.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.v_proj_ctx.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.o_proj.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.q_norm.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.k_norm.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.self_attn.k_norm_ctx.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.mlp.gate_proj.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.mlp.up_proj.weight", .{dl}));
        try req(sf, try std.fmt.bufPrint(&sbuf, "layers.{d}.mlp.down_proj.weight", .{dl}));

        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.input_ln_w", .{dl}), .f16, &.{mtp_h});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.post_ln_w", .{dl}), .f16, &.{mtp_h});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.qkv_w", .{dl}), .f16, &.{ mtp_q_ch + 2 * mtp_kv_ch, mtp_h });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kvctx_w", .{dl}), .f16, &.{ 2 * mtp_kv_ch, mtp_h });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.o_w", .{dl}), .f16, &.{ mtp_h, mtp_q_ch });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.q_norm_w", .{dl}), .f16, &.{mtp_d});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.k_norm_w", .{dl}), .f16, &.{mtp_d});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kctx_norm_w", .{dl}), .f16, &.{mtp_d});
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.gate_up_w", .{dl}), .f16, &.{ 2 * mi, mtp_h });
        try model_pack.pushPlanSpec(allocator, specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.down_w", .{dl}), .f16, &.{ mtp_h, mi });
    }
}

fn writeInkling2Mtp(
    allocator: std.mem.Allocator,
    sw: *hix2pack.PackStreamWriter,
    sf: *const st.SafetensorsFile,
    mc: model_config.ModelConfig,
) !void {
    if (sf.getTensor("mtp.w1") != null) {
        return writeCompanionShard(sw, sf, "mtp.");
    }
    const w1_tm = sf.getTensor("markov_head.markov_w1.weight") orelse return error.IncompleteMtpShard;
    if (w1_tm.shapeSlice().len < 2) return failShapeMismatchDetail("markov_head.markov_w1.weight", "expected ndim>=2, got {d}", .{w1_tm.shapeSlice().len});

    const mr: usize = @intCast(mc.mtp_markov_rank);
    const mi: usize = @intCast(mc.mtp_intermediate_size);
    const mtp_layers: usize = @intCast(mc.mtp_num_hidden_layers);
    const mtp_d: usize = @intCast(mc.mtp_head_dim);
    const mtp_q_ch: usize = @as(usize, mc.mtp_num_attention_heads) * mtp_d;
    const mtp_kv_ch: usize = @as(usize, mc.mtp_num_key_value_heads) * mtp_d;
    const mtp_h: usize = @intCast(mc.mtp_hidden_size);
    const w1_rows: usize = @intCast(w1_tm.shapeSlice()[0]);
    const w1_cols: usize = @intCast(w1_tm.shapeSlice()[1]);
    if (w1_cols != mr) return failShapeMismatch("markov_head.markov_w1.weight[1]", mr, w1_cols);

    const writeConv = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, msf: *const st.SafetensorsFile, src_k: []const u8, dst_k: []const u8, dt: st.DType, expect_elems: usize) !void {
            const tm = msf.getTensor(src_k) orelse return error.MissingMtpTensor;
            if (tm.numel() != expect_elems) return failShapeMismatch(src_k, expect_elems, tm.numel());
            const b = if (dt == .f16) try convertTensorToF16BytesLocal(al, msf, tm) else try convertTensorToF32BytesLocal(al, msf, tm);
            defer al.free(b);
            try writer.writeNextEntry(dst_k, b);
        }
    }.go;

    const writeStacked = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, msf: *const st.SafetensorsFile, src_keys: []const []const u8, dst_k: []const u8, dt: st.DType, expect_each: []const usize) !void {
            var chunks = try al.alloc([]align(64) u8, src_keys.len);
            var inited: usize = 0;
            defer {
                for (0..inited) |i| al.free(chunks[i]);
                al.free(chunks);
            }
            var tot: usize = 0;
            for (src_keys, 0..) |sk, i| {
                const tm = msf.getTensor(sk) orelse return error.MissingMtpTensor;
                if (tm.numel() != expect_each[i]) return failShapeMismatch(sk, expect_each[i], tm.numel());
                chunks[i] = if (dt == .f16) try convertTensorToF16BytesLocal(al, msf, tm) else try convertTensorToF32BytesLocal(al, msf, tm);
                inited = i + 1;
                tot += chunks[i].len;
            }
            const joined = try al.alloc(u8, tot);
            defer al.free(joined);
            var off: usize = 0;
            for (chunks) |c| {
                @memcpy(joined[off..][0..c.len], c);
                off += c.len;
            }
            try writer.writeNextEntry(dst_k, joined);
        }
    }.go;

    try writeConv(allocator, sw, sf, "fuse_weight", "mtp.fuse_weight", .f32, 16);
    {
        var dks = try allocator.alloc([]const u8, mtp_layers);
        defer allocator.free(dks);
        var dks_buf = try allocator.alloc([]u8, mtp_layers);
        defer {
            for (dks_buf) |b| allocator.free(b);
            allocator.free(dks_buf);
        }
        var exp_d = try allocator.alloc(usize, mtp_layers);
        defer allocator.free(exp_d);
        for (0..mtp_layers) |dl| {
            dks_buf[dl] = try std.fmt.allocPrint(allocator, "layers.{d}.dflare_norm.weight", .{dl});
            dks[dl] = dks_buf[dl];
            exp_d[dl] = mtp_h;
        }
        try writeStacked(allocator, sw, sf, dks, "mtp.dflare_backbone_w", .f16, exp_d);
    }
    try writeConv(allocator, sw, sf, "markov_head.dflare_norm.weight", "mtp.dflare_markov_w", .f16, mtp_h);
    try writeConv(allocator, sw, sf, "mask_embed", "mtp.mask_embed", .f16, mtp_h);
    try writeConv(allocator, sw, sf, "norm.weight", "mtp.norm_w", .f16, mtp_h);
    {
        const w1_raw = try convertTensorToF16BytesLocal(allocator, sf, w1_tm);
        defer allocator.free(w1_raw);
        try sw.writeNextEntry("mtp.w1", w1_raw);
        const w1_u16 = std.mem.bytesAsSlice(u16, w1_raw);
        const draft_ids = try computeHotVocabIdsLocal(
            allocator,
            w1_u16,
            w1_cols,
            @min(@as(usize, mc.vocab_size), w1_rows),
            DEFAULT_DRAFT_VOCAB_SIZE,
        );
        defer allocator.free(draft_ids);
        try sw.writeNextEntry("mtp.draft_vocab_ids", std.mem.sliceAsBytes(draft_ids));
    }
    {
        const rp_tm = sf.getTensor("markov_head.rnn_proj.weight") orelse return error.MissingMtpTensor;
        const cols_tot = 2 * mr + 2 * mtp_h;
        if (rp_tm.numel() != (3 * mr) * cols_tot) return failShapeMismatch("markov_head.rnn_proj.weight", (3 * mr) * cols_tot, rp_tm.numel());
        const rp_raw = try convertTensorToF16BytesLocal(allocator, sf, rp_tm);
        defer allocator.free(rp_raw);
        const rp = std.mem.bytesAsSlice(u16, rp_raw);

        const wt = try allocator.alloc(u16, (2 * mr) * (3 * mr));
        defer allocator.free(wt);
        for (0..(3 * mr)) |r_i| {
            for (0..(2 * mr)) |c_i| {
                wt[c_i * (3 * mr) + r_i] = rp[r_i * cols_tot + c_i];
            }
        }
        try sw.writeNextEntry("mtp.rnn_wt", std.mem.sliceAsBytes(wt));

        const wh = try allocator.alloc(u16, (3 * mr) * mtp_h);
        defer allocator.free(wh);
        const wf = try allocator.alloc(u16, (3 * mr) * mtp_h);
        defer allocator.free(wf);
        for (0..(3 * mr)) |r_i| {
            @memcpy(wh[r_i * mtp_h ..][0..mtp_h], rp[r_i * cols_tot + 2 * mr ..][0..mtp_h]);
            @memcpy(wf[r_i * mtp_h ..][0..mtp_h], rp[r_i * cols_tot + 2 * mr + mtp_h ..][0..mtp_h]);
        }
        try sw.writeNextEntry("mtp.rnn_wh", std.mem.sliceAsBytes(wh));
        try sw.writeNextEntry("mtp.rnn_wf", std.mem.sliceAsBytes(wf));
    }
    try writeConv(allocator, sw, sf, "markov_head.rnn_proj.bias", "mtp.rnn_bias", .f32, 3 * mr);
    try writeConv(allocator, sw, sf, "markov_head.hidden_out.weight", "mtp.hidden_out_w", .f16, mtp_h * mr);
    try writeConv(allocator, sw, sf, "markov_head.hidden_out.bias", "mtp.hidden_out_b", .f32, mtp_h);

    var sbuf0: [256]u8 = undefined;
    var sbuf1: [256]u8 = undefined;
    var sbuf2: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;
    for (0..mtp_layers) |dl| {
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.input_layernorm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.input_ln_w", .{dl}), .f16, mtp_h);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.post_attention_layernorm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.post_ln_w", .{dl}), .f16, mtp_h);
        {
            const ks = [_][]const u8{
                try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.q_proj.weight", .{dl}),
                try std.fmt.bufPrint(&sbuf1, "layers.{d}.self_attn.k_proj.weight", .{dl}),
                try std.fmt.bufPrint(&sbuf2, "layers.{d}.self_attn.v_proj.weight", .{dl}),
            };
            const exps = [_]usize{ mtp_q_ch * mtp_h, mtp_kv_ch * mtp_h, mtp_kv_ch * mtp_h };
            try writeStacked(allocator, sw, sf, &ks, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.qkv_w", .{dl}), .f16, &exps);
        }
        {
            const ks = [_][]const u8{
                try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_proj_ctx.weight", .{dl}),
                try std.fmt.bufPrint(&sbuf1, "layers.{d}.self_attn.v_proj_ctx.weight", .{dl}),
            };
            const exps = [_]usize{ mtp_kv_ch * mtp_h, mtp_kv_ch * mtp_h };
            try writeStacked(allocator, sw, sf, &ks, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kvctx_w", .{dl}), .f16, &exps);
        }
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.o_proj.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.o_w", .{dl}), .f16, mtp_h * mtp_q_ch);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.q_norm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.q_norm_w", .{dl}), .f16, mtp_d);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_norm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.k_norm_w", .{dl}), .f16, mtp_d);
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_norm_ctx.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kctx_norm_w", .{dl}), .f16, mtp_d);
        {
            const g_tm = sf.getTensor(try std.fmt.bufPrint(&sbuf0, "layers.{d}.mlp.gate_proj.weight", .{dl})) orelse return error.MissingMtpTensor;
            const u_tm = sf.getTensor(try std.fmt.bufPrint(&sbuf1, "layers.{d}.mlp.up_proj.weight", .{dl})) orelse return error.MissingMtpTensor;
            if (g_tm.numel() != mi * mtp_h) return failShapeMismatch(g_tm.name, mi * mtp_h, g_tm.numel());
            if (u_tm.numel() != mi * mtp_h) return failShapeMismatch(u_tm.name, mi * mtp_h, u_tm.numel());
            const g_raw = try convertTensorToF16BytesLocal(allocator, sf, g_tm);
            defer allocator.free(g_raw);
            const u_raw = try convertTensorToF16BytesLocal(allocator, sf, u_tm);
            defer allocator.free(u_raw);
            const g16 = std.mem.bytesAsSlice(u16, g_raw);
            const u16s = std.mem.bytesAsSlice(u16, u_raw);
            const gu = try allocator.alloc(u16, 2 * mi * mtp_h);
            defer allocator.free(gu);
            for (0..mi) |r_i| {
                @memcpy(gu[(2 * r_i) * mtp_h ..][0..mtp_h], g16[r_i * mtp_h ..][0..mtp_h]);
                @memcpy(gu[(2 * r_i + 1) * mtp_h ..][0..mtp_h], u16s[r_i * mtp_h ..][0..mtp_h]);
            }
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "mtp.L{d}.gate_up_w", .{dl}), std.mem.sliceAsBytes(gu));
        }
        try writeConv(allocator, sw, sf, try std.fmt.bufPrint(&sbuf0, "layers.{d}.mlp.down_proj.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.down_w", .{dl}), .f16, mtp_h * mi);
    }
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
    if (rs_tm.numel() != rows) return failShapeMismatch(rs_tm.name, rows, rs_tm.numel());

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

fn hasAnyTensor(sf: *const st.SafetensorsFile, names: []const []const u8) bool {
    for (names) |name| {
        if (sf.getTensor(name) != null) return true;
    }
    return false;
}

/// Validates that `static.safetensors` contains the core base tensors required
/// by the HI2 v7 Inkling loader (`embed`, `embed_norm`, final `norm`, `unembed`/`lm_head`).
pub fn validateStaticBaseWeights(sf: *const st.SafetensorsFile) !void {
    if (!hasAnyTensor(sf, &.{
        "embed_tokens.weight",
        "model.llm.embed.weight",
        "model.language_model.embed_tokens.weight",
        "model.llm.embed.hi2v7_codes",
        "embed_tokens.hi2v7_codes",
    })) return error.MissingStaticBaseWeight;
    if (!hasAnyTensor(sf, &.{
        "embed_norm.weight",
        "model.llm.embed_norm.weight",
        "model.language_model.embed_tokens.embed_norm.weight",
    })) return error.MissingStaticBaseWeight;
    if (!hasAnyTensor(sf, &.{
        "norm.weight",
        "model.llm.norm.weight",
        "model.language_model.norm.weight",
    })) return error.MissingStaticBaseWeight;
    if (!hasAnyTensor(sf, &.{
        "lm_head.weight",
        "model.llm.unembed.weight",
        "model.llm.unembed.hi2v7_codes",
        "lm_head.hi2v7_codes",
    })) return error.MissingStaticBaseWeight;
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

    if (model_pack.checkExistingPack(allocator, out_pack_path, hix2pack.PACK_FLAG_HI2_V7, null)) |hdr| {
        return hdr;
    }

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
    if (!fileExistsPath(allocator, static_path)) return error.MissingStaticShard;
    var static_sf: ?st.SafetensorsFile = try st.SafetensorsFile.open(allocator, static_path);
    defer if (static_sf) |*sf| sf.deinit();
    try validateStaticBaseWeights(&static_sf.?);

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

    if (vis_sf) |*sf| try planInkling2Vision(allocator, &specs, sf, mc);
    if (mtp_sf) |*sf| try planInkling2Mtp(allocator, &specs, sf, mc);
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

    if (vis_sf) |*sf| try writeInkling2Vision(allocator, &sw, sf, mc);
    if (mtp_sf) |*sf| try writeInkling2Mtp(allocator, &sw, sf, mc);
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
        \\  },
        \\  "vision_config": {
        \\    "hidden_size": 16,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "projection_hidden_dim": 32,
        \\    "native_patch_size": 2,
        \\    "adapter_merge_size": 2,
        \\    "posemb_grid_size": 2
        \\  },
        \\  "mtp_config": {
        \\    "hidden_size": 16,
        \\    "intermediate_size": 32,
        \\    "markov_rank": 8,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 4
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

    // Complete minimal raw BF16 vision shard matching vision_config above (vd=16, vm=32, H=128, patch=2, grid=2, merge=2).
    const vd: usize = 16;
    const vm: usize = 32;
    const vis_patch_raw: usize = 3 * 2 * 2;
    const vis_pos_len: usize = 2 * 2;
    const vis_merge_sq: usize = 2 * 2;
    const v_patch_bf16 = try alloc.alloc(u16, vd * vis_patch_raw);
    defer alloc.free(v_patch_bf16);
    @memset(v_patch_bf16, 0x3F80); // 1.0 BF16
    const v_pos_bf16 = try alloc.alloc(u16, vis_pos_len * vd);
    defer alloc.free(v_pos_bf16);
    @memset(v_pos_bf16, 0x3F00); // 0.5 BF16
    const v_ce_bf16 = try alloc.alloc(u16, vd);
    defer alloc.free(v_ce_bf16);
    @memset(v_ce_bf16, 0x3F80); // 1.0 BF16
    const v_cp_bf16 = try alloc.alloc(u16, vd);
    defer alloc.free(v_cp_bf16);
    @memset(v_cp_bf16, 0x4000); // 2.0 BF16
    const v_vec_d = try alloc.alloc(u16, vd);
    defer alloc.free(v_vec_d);
    @memset(v_vec_d, 0x3F80);
    const v_vec_m = try alloc.alloc(u16, vm);
    defer alloc.free(v_vec_m);
    @memset(v_vec_m, 0x3F00);
    const v_dd = try alloc.alloc(u16, vd * vd);
    defer alloc.free(v_dd);
    @memset(v_dd, 0x3F80);
    const v_md = try alloc.alloc(u16, vm * vd);
    defer alloc.free(v_md);
    @memset(v_md, 0x3F80);
    const v_dm = try alloc.alloc(u16, vd * vm);
    defer alloc.free(v_dm);
    @memset(v_dm, 0x3F80);
    const v_pin = try alloc.alloc(u16, vm * vis_merge_sq * vd);
    defer alloc.free(v_pin);
    @memset(v_pin, 0x3F80);
    const v_pout = try alloc.alloc(u16, H * vm);
    defer alloc.free(v_pout);
    @memset(v_pout, 0x4000);

    const vis_p = try std.fmt.allocPrint(alloc, "{s}/vision.safetensors", .{dir_v7});
    defer alloc.free(vis_p);
    try writeTestSafetensors(alloc, vis_p, &.{
        .{ .name = "model.visual.backbone.embeddings.patch_embedding.weight", .dtype = "BF16", .shape = &.{ vd, vis_patch_raw }, .data = std.mem.sliceAsBytes(v_patch_bf16) },
        .{ .name = "model.visual.backbone.embeddings.position_embedding", .dtype = "BF16", .shape = &.{ vis_pos_len, vd }, .data = std.mem.sliceAsBytes(v_pos_bf16) },
        .{ .name = "model.visual.backbone.embeddings.class_embedding", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_ce_bf16) },
        .{ .name = "model.visual.backbone.embeddings.cls_position_embedding", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_cp_bf16) },
        .{ .name = "model.visual.backbone.ln_pre.weight", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.ln_pre.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.proj_in.weight", .dtype = "BF16", .shape = &.{ vm, vis_merge_sq * vd }, .data = std.mem.sliceAsBytes(v_pin) },
        .{ .name = "model.visual.proj_out.weight", .dtype = "BF16", .shape = &.{ H, vm }, .data = std.mem.sliceAsBytes(v_pout) },
        .{ .name = "model.visual.backbone.layers.0.ln_1.weight", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.ln_1.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{ vd, vd }, .data = std.mem.sliceAsBytes(v_dd) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.k_proj.weight", .dtype = "BF16", .shape = &.{ vd, vd }, .data = std.mem.sliceAsBytes(v_dd) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.v_proj.weight", .dtype = "BF16", .shape = &.{ vd, vd }, .data = std.mem.sliceAsBytes(v_dd) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.q_proj.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.k_proj.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.v_proj.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.out_proj.weight", .dtype = "BF16", .shape = &.{ vd, vd }, .data = std.mem.sliceAsBytes(v_dd) },
        .{ .name = "model.visual.backbone.layers.0.self_attn.out_proj.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.ls_1.gamma", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.ln_2.weight", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.ln_2.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.mlp.c_fc.weight", .dtype = "BF16", .shape = &.{ vm, vd }, .data = std.mem.sliceAsBytes(v_md) },
        .{ .name = "model.visual.backbone.layers.0.mlp.c_fc.bias", .dtype = "BF16", .shape = &.{vm}, .data = std.mem.sliceAsBytes(v_vec_m) },
        .{ .name = "model.visual.backbone.layers.0.mlp.c_proj.weight", .dtype = "BF16", .shape = &.{ vd, vm }, .data = std.mem.sliceAsBytes(v_dm) },
        .{ .name = "model.visual.backbone.layers.0.mlp.c_proj.bias", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
        .{ .name = "model.visual.backbone.layers.0.ls_2.gamma", .dtype = "BF16", .shape = &.{vd}, .data = std.mem.sliceAsBytes(v_vec_d) },
    });

    const base_bf16 = [_]u8{ 0x80, 0x3F, 0x00, 0x40 };
    const static_v7_p = try std.fmt.allocPrint(alloc, "{s}/static.safetensors", .{dir_v7});
    defer alloc.free(static_v7_p);
    try writeTestSafetensors(alloc, static_v7_p, &.{
        .{ .name = "model.llm.embed.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
        .{ .name = "model.llm.norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
        .{ .name = "model.llm.unembed.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
    });

    const mtp_fuse = [_]f32{ 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
    const mtp_h: usize = 16;
    const mtp_i: usize = 32;
    const mtp_mr: usize = 8;
    const mtp_d: usize = 4;
    const mtp_q: usize = 4 * mtp_d;
    const mtp_kv: usize = 2 * mtp_d;
    const mtp_v: usize = 256;
    const mtp_w1 = try alloc.alloc(u16, mtp_v * mtp_mr);
    defer alloc.free(mtp_w1);
    @memset(mtp_w1, 0x3F80);
    const mtp_rnn = try alloc.alloc(u16, (3 * mtp_mr) * (2 * mtp_mr + 2 * mtp_h));
    defer alloc.free(mtp_rnn);
    @memset(mtp_rnn, 0x3F00);
    const mtp_vec_mr3 = try alloc.alloc(u16, 3 * mtp_mr);
    defer alloc.free(mtp_vec_mr3);
    @memset(mtp_vec_mr3, 0x3F80);
    const mtp_how = try alloc.alloc(u16, mtp_h * mtp_mr);
    defer alloc.free(mtp_how);
    @memset(mtp_how, 0x3F80);
    const mtp_vec_h = try alloc.alloc(u16, mtp_h);
    defer alloc.free(mtp_vec_h);
    @memset(mtp_vec_h, 0x3F80);
    const mtp_vec_d = try alloc.alloc(u16, mtp_d);
    defer alloc.free(mtp_vec_d);
    @memset(mtp_vec_d, 0x3F80);
    const mtp_qh = try alloc.alloc(u16, mtp_q * mtp_h);
    defer alloc.free(mtp_qh);
    @memset(mtp_qh, 0x3F80);
    const mtp_kvh = try alloc.alloc(u16, mtp_kv * mtp_h);
    defer alloc.free(mtp_kvh);
    @memset(mtp_kvh, 0x3F80);
    const mtp_hq = try alloc.alloc(u16, mtp_h * mtp_q);
    defer alloc.free(mtp_hq);
    @memset(mtp_hq, 0x3F80);
    const mtp_ih = try alloc.alloc(u16, mtp_i * mtp_h);
    defer alloc.free(mtp_ih);
    @memset(mtp_ih, 0x3F80);
    const mtp_up = try alloc.alloc(u16, mtp_i * mtp_h);
    defer alloc.free(mtp_up);
    @memset(mtp_up, 0x4000);
    const mtp_hi = try alloc.alloc(u16, mtp_h * mtp_i);
    defer alloc.free(mtp_hi);
    @memset(mtp_hi, 0x3F80);

    const mtp_p = try std.fmt.allocPrint(alloc, "{s}/mtp.safetensors", .{dir_v7});
    defer alloc.free(mtp_p);
    try writeTestSafetensors(alloc, mtp_p, &.{
        .{ .name = "fuse_weight", .dtype = "F32", .shape = &.{ 4, 4 }, .data = std.mem.sliceAsBytes(&mtp_fuse) },
        .{ .name = "layers.0.dflare_norm.weight", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "markov_head.dflare_norm.weight", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "mask_embed", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "norm.weight", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "markov_head.markov_w1.weight", .dtype = "BF16", .shape = &.{ mtp_v, mtp_mr }, .data = std.mem.sliceAsBytes(mtp_w1) },
        .{ .name = "markov_head.rnn_proj.weight", .dtype = "BF16", .shape = &.{ 3 * mtp_mr, 2 * mtp_mr + 2 * mtp_h }, .data = std.mem.sliceAsBytes(mtp_rnn) },
        .{ .name = "markov_head.rnn_proj.bias", .dtype = "BF16", .shape = &.{3 * mtp_mr}, .data = std.mem.sliceAsBytes(mtp_vec_mr3) },
        .{ .name = "markov_head.hidden_out.weight", .dtype = "BF16", .shape = &.{ mtp_h, mtp_mr }, .data = std.mem.sliceAsBytes(mtp_how) },
        .{ .name = "markov_head.hidden_out.bias", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "layers.0.input_layernorm.weight", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "layers.0.post_attention_layernorm.weight", .dtype = "BF16", .shape = &.{mtp_h}, .data = std.mem.sliceAsBytes(mtp_vec_h) },
        .{ .name = "layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{ mtp_q, mtp_h }, .data = std.mem.sliceAsBytes(mtp_qh) },
        .{ .name = "layers.0.self_attn.k_proj.weight", .dtype = "BF16", .shape = &.{ mtp_kv, mtp_h }, .data = std.mem.sliceAsBytes(mtp_kvh) },
        .{ .name = "layers.0.self_attn.v_proj.weight", .dtype = "BF16", .shape = &.{ mtp_kv, mtp_h }, .data = std.mem.sliceAsBytes(mtp_kvh) },
        .{ .name = "layers.0.self_attn.k_proj_ctx.weight", .dtype = "BF16", .shape = &.{ mtp_kv, mtp_h }, .data = std.mem.sliceAsBytes(mtp_kvh) },
        .{ .name = "layers.0.self_attn.v_proj_ctx.weight", .dtype = "BF16", .shape = &.{ mtp_kv, mtp_h }, .data = std.mem.sliceAsBytes(mtp_kvh) },
        .{ .name = "layers.0.self_attn.o_proj.weight", .dtype = "BF16", .shape = &.{ mtp_h, mtp_q }, .data = std.mem.sliceAsBytes(mtp_hq) },
        .{ .name = "layers.0.self_attn.q_norm.weight", .dtype = "BF16", .shape = &.{mtp_d}, .data = std.mem.sliceAsBytes(mtp_vec_d) },
        .{ .name = "layers.0.self_attn.k_norm.weight", .dtype = "BF16", .shape = &.{mtp_d}, .data = std.mem.sliceAsBytes(mtp_vec_d) },
        .{ .name = "layers.0.self_attn.k_norm_ctx.weight", .dtype = "BF16", .shape = &.{mtp_d}, .data = std.mem.sliceAsBytes(mtp_vec_d) },
        .{ .name = "layers.0.mlp.gate_proj.weight", .dtype = "BF16", .shape = &.{ mtp_i, mtp_h }, .data = std.mem.sliceAsBytes(mtp_ih) },
        .{ .name = "layers.0.mlp.up_proj.weight", .dtype = "BF16", .shape = &.{ mtp_i, mtp_h }, .data = std.mem.sliceAsBytes(mtp_up) },
        .{ .name = "layers.0.mlp.down_proj.weight", .dtype = "BF16", .shape = &.{ mtp_h, mtp_i }, .data = std.mem.sliceAsBytes(mtp_hi) },
    });

    var log_buf: std.Io.Writer.Allocating = .init(alloc);
    defer log_buf.deinit();
    const hdr = try packQadInkling2RunAtomic(alloc, dir_v7, pack_out, &log_buf.writer);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V7) != 0);
    try std.testing.expect((hdr.meta.flags & 1) != 0); // vision
    try std.testing.expect((hdr.meta.flags & 2) != 0); // mtp

    // Repeating packQadInkling2RunAtomic under lock must reuse existing HI2 v7 pack without rebuilding.
    var log_buf2: std.Io.Writer.Allocating = .init(alloc);
    defer log_buf2.deinit();
    const hdr2 = try packQadInkling2RunAtomic(alloc, dir_v7, pack_out, &log_buf2.writer);
    try std.testing.expectEqual(hdr.num_entries, hdr2.num_entries);
    try std.testing.expectEqual(hdr.payload_bytes, hdr2.payload_bytes);
    try std.testing.expectEqual(@as(usize, 0), log_buf2.written().len);

    var stream = try hix2pack.Hix2PackStream.open(alloc, pack_out, false, false);
    defer stream.deinit();
    try std.testing.expectEqual(Inkling2ExpertFormat.hi2blob7_v7, detectExpertFormat(&stream));
    // Verify transformed runtime vision entries matching VisionModel.initFromPack.
    const patch_e = stream.getEntry("vis.patch_w") orelse return error.MissingEntry;
    try std.testing.expectEqual(st.DType.f16, patch_e.dtype);
    try std.testing.expectEqual(@as(u64, 64), patch_e.shape[1]);
    const patch_bytes = try stream.readEntryAlloc(alloc, "vis.patch_w");
    defer alloc.free(patch_bytes);
    const patch_u16 = std.mem.bytesAsSlice(u16, patch_bytes);
    try std.testing.expectEqual(@as(u16, 0x3C00), patch_u16[0]); // 1.0 F16
    try std.testing.expectEqual(@as(u16, 0x0000), patch_u16[vis_patch_raw]); // zero-padded tail

    const cls_bytes = try stream.readEntryAlloc(alloc, "vis.cls");
    defer alloc.free(cls_bytes);
    const cls_f32 = std.mem.bytesAsSlice(f32, cls_bytes);
    try std.testing.expectEqual(@as(f32, 3.0), cls_f32[0]); // 1.0 + 2.0

    const qkv_e = stream.getEntry("vis.L0.qkv_w") orelse return error.MissingEntry;
    try std.testing.expectEqual(st.DType.f16, qkv_e.dtype);
    try std.testing.expectEqual(@as(u64, 3 * vd), qkv_e.shape[0]);
    try std.testing.expect(stream.getEntry("vis.proj_out_w") != null);
    try std.testing.expect(stream.getEntry("vis.L0.qkv_b") != null);
    try std.testing.expect(stream.getEntry("vis.L0.fc_w") != null);
    try std.testing.expect(stream.getEntry("vis.L0.proj_w") != null);
    try std.testing.expect(stream.getEntry("vis.proj_out.weight") == null);
    try std.testing.expect(stream.getEntry("mtp.fuse_weight") != null);
    try std.testing.expect(stream.getEntry("mtp.w1") != null);
    try std.testing.expect(stream.getEntry("mtp.draft_vocab_ids") != null);
    try std.testing.expect(stream.getEntry("mtp.rnn_wt") != null);
    try std.testing.expect(stream.getEntry("mtp.rnn_wh") != null);
    try std.testing.expect(stream.getEntry("mtp.rnn_wf") != null);
    try std.testing.expect(stream.getEntry("mtp.hidden_out_w") != null);
    try std.testing.expect(stream.getEntry("mtp.L0.input_ln_w") != null);
    try std.testing.expect(stream.getEntry("mtp.L0.qkv_w") != null);
    try std.testing.expect(stream.getEntry("mtp.L0.kvctx_w") != null);
    try std.testing.expect(stream.getEntry("mtp.L0.down_w") != null);
    try std.testing.expect(stream.getEntry("mtp.markov_head.markov_w1.weight") == null);
    const gu_bytes = try stream.readEntryAlloc(alloc, "mtp.L0.gate_up_w");
    defer alloc.free(gu_bytes);
    const gu_u16 = std.mem.bytesAsSlice(u16, gu_bytes);
    try std.testing.expectEqual(@as(u16, 0x3C00), gu_u16[0]); // row 0 = gate[0] (1.0 F16)
    try std.testing.expectEqual(@as(u16, 0x4000), gu_u16[mtp_h]); // row 1 = up[0] (2.0 F16)

    // Incomplete vision shard must fail loudly instead of emitting an unloadable pack with vision flag set.
    const bad_vis_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/v7_bad_vis", .{tmp.sub_path});
    defer alloc.free(bad_vis_dir);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, bad_vis_dir);
    const bad_vis_pack = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/bad_vis.hix2pack", .{tmp.sub_path});
    defer alloc.free(bad_vis_pack);
    const bad_cfg_p = try std.fmt.allocPrint(alloc, "{s}/config.json", .{bad_vis_dir});
    defer alloc.free(bad_cfg_p);
    try writeTestFile(alloc, bad_cfg_p,
        \\{
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": { "quant_method": "hi2", "format_version": "7.0" },
        \\  "text_config": {
        \\    "hidden_size": 128, "num_hidden_layers": 1, "n_routed_experts": 1, "intermediate_size": 128,
        \\    "vocab_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
        \\    "n_layers_per_attn_res_block": 1,
        \\    "loop_config": { "core_start": 0, "core_end": 0, "num_passes": 1, "gate_rank": 16 }
        \\  }
        \\}
    );
    const bad_l0 = try std.fmt.allocPrint(alloc, "{s}/layer_00.safetensors", .{bad_vis_dir});
    defer alloc.free(bad_l0);
    try writeTestSafetensors(alloc, bad_l0, &.{
        .{ .name = "L0.moe.e0.w13.hi2v7_codes", .dtype = "U32", .shape = &.{codes_w13.len}, .data = std.mem.sliceAsBytes(codes_w13) },
        .{ .name = "L0.moe.e0.w13.hi2v7_row_scale", .dtype = "F16", .shape = &.{rs_w13.len}, .data = std.mem.sliceAsBytes(rs_w13) },
        .{ .name = "L0.moe.e0.w2.hi2v7_codes", .dtype = "U32", .shape = &.{codes_w2.len}, .data = std.mem.sliceAsBytes(codes_w2) },
        .{ .name = "L0.moe.e0.w2.hi2v7_row_scale", .dtype = "F16", .shape = &.{rs_w2.len}, .data = std.mem.sliceAsBytes(rs_w2) },
    });
    const bad_static_p = try std.fmt.allocPrint(alloc, "{s}/static.safetensors", .{bad_vis_dir});
    defer alloc.free(bad_static_p);
    try std.testing.expectError(error.MissingStaticShard, packQadInkling2RunAtomic(alloc, bad_vis_dir, bad_vis_pack, &log_buf2.writer));
    try writeTestSafetensors(alloc, bad_static_p, &.{
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
    });
    try std.testing.expectError(error.MissingStaticBaseWeight, packQadInkling2RunAtomic(alloc, bad_vis_dir, bad_vis_pack, &log_buf2.writer));
    try writeTestSafetensors(alloc, bad_static_p, &.{
        .{ .name = "model.llm.embed.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
        .{ .name = "model.llm.norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
        .{ .name = "model.llm.unembed.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
    });
    const bad_vis_p = try std.fmt.allocPrint(alloc, "{s}/vision.safetensors", .{bad_vis_dir});
    defer alloc.free(bad_vis_p);
    try writeTestSafetensors(alloc, bad_vis_p, &.{
        .{ .name = "model.visual.proj_out.weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
    });
    try std.testing.expectError(error.IncompleteVisionShard, packQadInkling2RunAtomic(alloc, bad_vis_dir, bad_vis_pack, &log_buf2.writer));
    const bad_vis_pz = try alloc.allocSentinel(u8, bad_vis_p.len, 0);
    defer alloc.free(bad_vis_pz);
    @memcpy(bad_vis_pz, bad_vis_p);
    util.common.unlinkZ(bad_vis_pz.ptr);
    const bad_mtp_p = try std.fmt.allocPrint(alloc, "{s}/mtp.safetensors", .{bad_vis_dir});
    defer alloc.free(bad_mtp_p);
    try writeTestSafetensors(alloc, bad_mtp_p, &.{
        .{ .name = "fuse_weight", .dtype = "BF16", .shape = &.{2}, .data = &base_bf16 },
    });
    try std.testing.expectError(error.IncompleteMtpShard, packQadInkling2RunAtomic(alloc, bad_vis_dir, bad_vis_pack, &log_buf2.writer));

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
        \\  },
        \\  "vision_config": {
        \\    "hidden_size": 16,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "projection_hidden_dim": 32,
        \\    "native_patch_size": 2,
        \\    "adapter_merge_size": 2,
        \\    "posemb_grid_size": 2
        \\  },
        \\  "mtp_config": {
        \\    "hidden_size": 16,
        \\    "intermediate_size": 32,
        \\    "markov_rank": 8,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 4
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
    const bf16_data = [_]u8{ 0x80, 0x3F, 0x00, 0x40 }; // 1.0, 2.0 BF16 LE

    const static_p = try std.fmt.allocPrint(alloc, "{s}/static.safetensors", .{dir_v7});
    defer alloc.free(static_p);
    try writeTestSafetensors(alloc, static_p, &.{
        .{ .name = "model.llm.unembed.hi2v7_codes", .dtype = "U32", .shape = &.{u_codes.len}, .data = std.mem.sliceAsBytes(u_codes) },
        .{ .name = "model.llm.unembed.hi2v7_row_scale", .dtype = "F32", .shape = &.{u_rs.len}, .data = std.mem.sliceAsBytes(u_rs) },
        .{ .name = "model.llm.unembed.hi2v7_uniform_cid", .dtype = "U8", .shape = &.{1}, .data = &cid_p8 },
        .{ .name = "model.llm.layers.0.attn.wq_du.hi2v7_codes", .dtype = "U32", .shape = &.{q_codes.len}, .data = std.mem.sliceAsBytes(q_codes) },
        .{ .name = "model.llm.layers.0.attn.wq_du.hi2v7_row_scale", .dtype = "F32", .shape = &.{q_rs.len}, .data = std.mem.sliceAsBytes(q_rs) },
        .{ .name = "model.llm.layers.0.attn.wq_du.hi2v7_uniform_cid", .dtype = "U8", .shape = &.{1}, .data = &cid_p8 },
        .{ .name = "model.llm.embed.weight", .dtype = "BF16", .shape = &.{2}, .data = &bf16_data },
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &bf16_data },
        .{ .name = "model.llm.norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &bf16_data },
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

    // Verify decoded-dimension arena sizing covers full FP16 + sym-I8 even when blob is smaller.
    const q_ent = stream.getEntry("model.llm.layers.0.attn.wq_du.hi2v7blob") orelse return error.MissingEntry;
    const q_dec = try denseHi2V7DecodedBytes(&stream, q_ent);
    try std.testing.expectEqual(@as(usize, q_rows), q_dec.rows);
    try std.testing.expectEqual(@as(usize, H), q_dec.cols);
    try std.testing.expect(q_dec.fp16_bytes >= @as(usize, q_rows) * H * @sizeOf(u16) + 128);
    try std.testing.expect(q_dec.i8_bytes >= @as(usize, q_rows) * H + @as(usize, q_rows) * @sizeOf(f32) + 128);

    const u_ent = stream.getEntry("model.llm.unembed.hi2v7blob") orelse return error.MissingEntry;
    const u_dec = try denseHi2V7DecodedBytes(&stream, u_ent);
    try std.testing.expectEqual(@as(usize, u_rows), u_dec.rows);
    try std.testing.expectEqual(@as(usize, H), u_dec.cols);
    try std.testing.expect(u_dec.fp16_bytes >= @as(usize, u_rows) * H * @sizeOf(u16) + 128);
    try std.testing.expect(u_dec.i8_bytes >= @as(usize, u_rows) * H + @as(usize, u_rows) * @sizeOf(f32) + 128);

    // Legacy BF16 tensors pass through verbatim, and raw triplet fields are not leaked.
    try std.testing.expect(stream.getEntry("model.llm.unembed.hi2v7_codes") == null);
    try std.testing.expect(stream.getEntry("model.llm.unembed.hi2v7_row_scale") == null);
    try std.testing.expect(stream.getEntry("model.llm.unembed.hi2v7_uniform_cid") == null);
    try std.testing.expect(stream.getEntry("model.llm.embed_norm.weight") != null);
    try std.testing.expect(stream.getEntry("model.llm.layers.0.attn.wk_dv.weight") != null);

    // Verify static-tensor decode compatibility helpers (BF16->F32, BF16->F16, plain8 HI2BLOB7->unrotated F16).
    const en_f32_bytes = try readStaticAsF32(alloc, &stream, true, "embed_norm.weight", &.{"model.llm.embed_norm.weight"});
    defer alloc.free(en_f32_bytes);
    const en_f32 = std.mem.bytesAsSlice(f32, en_f32_bytes);
    try std.testing.expectEqual(@as(f32, 1.0), en_f32[0]);
    try std.testing.expectEqual(@as(f32, 2.0), en_f32[1]);

    const wk_f16_bytes = try readStaticAsF16(alloc, &stream, true, "L0.w_k", &.{"model.llm.layers.0.attn.wk_dv.weight"}, &.{}, 1, 2);
    defer alloc.free(wk_f16_bytes);
    const wk_f16 = std.mem.bytesAsSlice(u16, wk_f16_bytes);
    try std.testing.expectEqual(@as(u16, 0x3C00), wk_f16[0]); // 1.0 F16
    try std.testing.expectEqual(@as(u16, 0x4000), wk_f16[1]); // 2.0 F16

    const lm_f16_bytes = try readStaticAsF16(alloc, &stream, true, "lm_head.weight", &.{"model.llm.unembed.weight"}, &.{"model.llm.unembed.hi2v7blob"}, 34, H);
    defer alloc.free(lm_f16_bytes);
    try std.testing.expectEqual(@as(usize, 34 * H * 2), lm_f16_bytes.len);
    const lm_f16 = std.mem.bytesAsSlice(u16, lm_f16_bytes);
    const ref_i8 = try alloc.alloc(i8, u_rows * H);
    defer alloc.free(ref_i8);
    try hi2_v7.decodeSliceToI8(23, false, u_codes, u_rows, H, null, null, null, true, ref_i8);
    var ref_row: [H]f64 = undefined;
    for (0..H) |c| ref_row[c] = @as(f64, @floatFromInt(ref_i8[c])) * @as(f64, @floatCast(u_rs[0]));
    fwht_host.fwhtBlocksInplaceF64(&ref_row, 128);
    for (0..H) |c| {
        const exp_bits = util.common.f64ToF16Bits(ref_row[c] * fwht_host.pwSgnF64(@intCast(c), hi2_v7.SEED_COL));
        try std.testing.expectEqual(exp_bits, lm_f16[c]);
    }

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

test "inkling2 hi2_v7_pack diagnostics, EP ownership partitioning, and zero-guard dispatch" {
    var msg_buf: [256]u8 = undefined;
    const msg = formatShapeMismatch(&msg_buf, "model.llm.unembed.weight", 4096, 2048);
    try std.testing.expectEqualStrings("inkling2 shape mismatch for 'model.llm.unembed.weight': expected 4096, got 2048", msg);
    try std.testing.expectEqual(error.ShapeMismatch, failShapeMismatch("L0.w_q", 128, 64));

    try std.testing.expect(isV7MoeEntry("L0.moe.e0.w13.hi2v7blob"));
    try std.testing.expect(isV7MoeEntry("L15.moe.e127.w2.hi2v7_scale_mult"));
    try std.testing.expectEqual(@as(?usize, 0), parseV7MoeExpertIdx("L0.moe.e0.w13.hi2v7blob"));
    try std.testing.expectEqual(@as(?usize, 127), parseV7MoeExpertIdx("L15.moe.e127.w2.hi2v7_scale_mult"));
    try std.testing.expectEqual(@as(?usize, null), parseV7MoeExpertIdx("L0.moe.e.w13.hi2v7blob"));
    try std.testing.expect(!isV7MoeEntry("model.llm.unembed.hi2v7blob"));
    try std.testing.expect(!isV7MoeEntry("L0.w1.hi2blob"));

    // interMoe preserves full inter_glob (1152 = 9 * 128) for HI2-v7 EP under TP>1.
    try std.testing.expectEqual(@as(u32, 1152), interMoe(.hi2blob7_v7, 1152, 576, 2));
    try std.testing.expectEqual(@as(u32, 1152), interMoe(.hi2blob7_v7, 1152, 288, 4));
    try std.testing.expectEqual(@as(u32, 1152), interMoe(.hi2blob7_v7, 1152, 1152, 1));
    try std.testing.expectEqual(@as(u32, 576), interMoe(.hi2blob1_legacy, 1152, 576, 2));
    try std.testing.expectEqual(@as(usize, 2560), moeMaxRotCols(2560, 576, 1152));
    try std.testing.expectEqual(@as(usize, 1152), moeMaxRotCols(512, 576, 1152));

    // Disjoint complete ownership across TP=1, 2, 4, 8 for n_exp=128.
    const n_exp: usize = 128;
    for ([_]u32{ 1, 2, 4, 8 }) |tp_w| {
        var counts: [8]usize = @splat(0);
        for (0..n_exp) |eid| {
            var owners: usize = 0;
            for (0..tp_w) |rk| {
                if (isV7ExpertOwned(eid, tp_w, @intCast(rk))) {
                    owners += 1;
                    counts[rk] += 1;
                }
            }
            try std.testing.expectEqual(@as(usize, 1), owners);
        }
        for (0..tp_w) |rk| {
            try std.testing.expectEqual(n_exp / @as(usize, tp_w), counts[rk]);
        }
    }

    // canUseGroupedMoeV7 rejects zeroed EP entries on Metal, accepts partial EP on HIP, and rejects all-zero.
    var fake_k = std.mem.zeroes(hi2_v7_loader.Hi2V7Kernels);
    fake_k.is_metal = true;
    fake_k.moe_fwht_i8 = std.mem.zeroes(hal.KernelDesc);
    fake_k.moe_gemv_pair = std.mem.zeroes(hal.KernelDesc);
    fake_k.moe_gemv_pair_unrot128 = std.mem.zeroes(hal.KernelDesc);
    const valid_mat = hi2_v7_loader.Hi2V7Mat{
        .desc_va = 0x1000,
        .codes_va = 0x2000,
        .row_scale_va = 0x3000,
        .rows = 128,
        .cols = 128,
        .n_words = 64,
        .flags = 0,
        .blk_k = 0,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 0,
        .col_seed = 0,
        .row_seed = 0,
        .uniform_cid = 23,
    };
    var valid_w2 = valid_mat;
    valid_w2.rot_out = 128;
    var unowned = valid_mat;
    unowned.desc_va = 0;
    try std.testing.expect(canUseGroupedMoeV7(fake_k, &.{valid_mat}, &.{valid_w2}, 0x4000, 0x5000, 128, 128));
    try std.testing.expect(!canUseGroupedMoeV7(fake_k, &.{unowned}, &.{valid_w2}, 0x4000, 0x5000, 128, 128));
    var hip_k = fake_k;
    hip_k.is_metal = false;
    try std.testing.expect(canUseGroupedMoeV7(hip_k, &.{ valid_mat, unowned }, &.{ valid_w2, unowned }, 0x4000, 0x5000, 128, 128));
    try std.testing.expect(!canUseGroupedMoeV7(hip_k, &.{unowned}, &.{unowned}, 0x4000, 0x5000, 128, 128));

    // dispatchMoeExpertsV7 under TP=2 zeros exp_outs_va once with first_opts even when rank owns 0 pairs.
    const MockHal = struct {
        zero_calls: usize = 0,
        other_calls: usize = 0,
        first_barrier: bool = false,
        last_zero_words: u32 = 0,
        fn submitKernelEx(ctx: *anyopaque, _: hal.QueueHandle, kd: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, args: []const u8, _: ?*hal.Signal, opts: hal.DispatchOpts) hal.Error!void {
            const st_p: *@This() = @ptrCast(@alignCast(ctx));
            if (kd.symbol_ptr == 0xBEEF) {
                st_p.zero_calls += 1;
                st_p.first_barrier = opts.barrier;
                const za = std.mem.bytesAsValue(abi.Hix2ZeroU32Args, args[0..@sizeOf(abi.Hix2ZeroU32Args)]);
                st_p.last_zero_words = za.n_words;
            } else {
                st_p.other_calls += 1;
            }
        }
    };
    var mock = MockHal{};
    const vt = hal.DeviceHAL.VTable{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = undefined,
        .getKernel = undefined,
        .createQueue = undefined,
        .destroyQueue = undefined,
        .submitKernel = undefined,
        .submitKernelEx = MockHal.submitKernelEx,
        .flushQueue = undefined,
        .submitBarrier = undefined,
        .waitSignal = undefined,
        .pollSignal = undefined,
        .submitCopyAsync = undefined,
        .submitCopyBatchAsync = undefined,
        .copyH2D = undefined,
        .copyD2H = undefined,
        .allocSignal = undefined,
        .freeSignal = undefined,
        .simdCount = undefined,
        .gfxTarget = undefined,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
    };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };
    var zero_k = std.mem.zeroes(hal.KernelDesc);
    zero_k.symbol_ptr = 0xBEEF;
    const mats_w13 = [_]hi2_v7_loader.Hi2V7Mat{ unowned, valid_mat };
    const mats_w2 = [_]hi2_v7_loader.Hi2V7Mat{ unowned, valid_w2 };
    // rids = {0, 0} -> all owned by rank 0; rank 1 owns 0 pairs but MUST zero exp_outs_va with first_opts.barrier=true.
    try dispatchMoeExpertsV7(dev, .{ .dev_idx = 0, .idx = 0 }, fake_k, &mats_w13, &mats_w2, &.{ 0, 0 }, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 4096, 2, 128, 128, 4.0, 25.0, 2, 1, zero_k, .{ .barrier = true });
    try std.testing.expectEqual(@as(usize, 1), mock.zero_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.other_calls);
    try std.testing.expect(mock.first_barrier);
    try std.testing.expectEqual(@as(u32, (2 * 128 * 2) / 4), mock.last_zero_words);
}

test "planHipSortedMoeV7 handles EP, k_out, dynamic CU sort CTAs, and rejects invalid shapes" {
    var k = std.mem.zeroes(hi2_v7_loader.Hi2V7Kernels);
    k.is_metal = false;
    k.moe_fwht_i8 = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemv_pair = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemv_pair_unrot128 = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemm_sorted_sdot4_bm32 = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemm_sorted_sdot4_bm32_unrot128 = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemm_sorted_sdot4_bm32_p3tri = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemm_sorted_sdot4_bm32_unrot128_p3tri = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemm_sorted_sdot4_bm64_p3tri = std.mem.zeroes(hal.KernelDesc);
    k.moe_gemm_sorted_sdot4_bm64_unrot128_p3tri = std.mem.zeroes(hal.KernelDesc);

    var w13: [128]hi2_v7_loader.Hi2V7Mat = undefined;
    var w2: [128]hi2_v7_loader.Hi2V7Mat = undefined;
    for (0..128) |e| {
        const owned = (e % 2) == 1;
        w13[e] = std.mem.zeroes(hi2_v7_loader.Hi2V7Mat);
        w13[e].desc_va = if (owned) 0x10000 + e else 0;
        w13[e].uniform_cid = 17;
        w13[e].rot_in = 128;
        w13[e].rot_out = 1;
        w13[e].k_out = if (owned) 4 else 0;
        w13[e].col_seed = 0x1234;
        w2[e] = std.mem.zeroes(hi2_v7_loader.Hi2V7Mat);
        w2[e].desc_va = if (owned) 0x20000 + e else 0;
        w2[e].uniform_cid = 38;
        w2[e].rot_in = 128;
        w2[e].rot_out = 128;
        w2[e].k_out = 0;
        w2[e].col_seed = 0x5678;
    }

    const fake_kd = std.mem.zeroes(hal.KernelDesc);
    const sc = GroupedV7Scratch{
        .rids_va = 0x1000,
        .x_i8_va = 0x2000,
        .x_sc_va = 0x3000,
        .swiglu_f16_va = 0x4000,
        .sorted_ids_va = 0x5000,
        .cta_info_va = 0x6000,
        .num_ctas_va = 0x7000,
        .sorted_ids_bytes = 6144 * @sizeOf(i32),
        .cta_info_bytes = 1024 * @sizeOf(abi.Hix2MoeCtaInfo),
        .gu_bytes = 6144 * 2304 * 2,
        .moe_sort_hist_k = fake_kd,
        .moe_sort_scatter_k = fake_kd,
        .zero_u32_k = fake_kd,
        .tp_world = 2,
        .tp_rank = 1,
        .cu_count = 72,
    };

    const plan = planHipSortedMoeV7(k, &w13, &w2, 768, 8, 2304, 1152, sc) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 64), plan.tile_bm);
    try std.testing.expect(!plan.use_wmma);
    try std.testing.expect(plan.p3tri_w13_ok);
    try std.testing.expect(plan.p3tri_w2_ok);
    try std.testing.expect(plan.w13_has_k_out);
    try std.testing.expectEqual(@as(u32, 64), plan.eff_exp);
    try std.testing.expectEqual(@as(u32, (2 << 8) | (1 << 16)), plan.ep_bits);
    try std.testing.expectEqual(@as(u32, 24), plan.g_sort_par);
    try std.testing.expectEqual(moeMaxCtas(6144, 64, 64), plan.moe_grid_y);
    try std.testing.expectEqual(plan.ep_bits | (8 << abi.HIX2_HI2V7_X_RAW_DIV_SHIFT), moeSortedW13Flags(plan.ep_bits, plan.w13_has_k_out, 8));

    // Dynamic CU cap clamps g_sort_par cleanly on smaller GPUs.
    var sc_small = sc;
    sc_small.cu_count = 16;
    const plan_small = planHipSortedMoeV7(k, &w13, &w2, 768, 8, 2304, 1152, sc_small) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 16), plan_small.g_sort_par);

    // Small DSpark verify / decode stays on GEMV path (m_tokens < 16).
    try std.testing.expect(planHipSortedMoeV7(k, &w13, &w2, 7, 8, 2304, 1152, sc) == null);

    // Metal stays on NAX path.
    var km = k;
    km.is_metal = true;
    try std.testing.expect(planHipSortedMoeV7(km, &w13, &w2, 768, 8, 2304, 1152, sc) == null);

    // blk_k != 0 with exp_u4_va != 0 safely bails to GEMV.
    var w13_u4 = w13;
    w13_u4[1].blk_k = 16;
    w13_u4[1].exp_u4_va = 0x9999;
    try std.testing.expect(planHipSortedMoeV7(k, &w13_u4, &w2, 768, 8, 2304, 1152, sc) == null);

    // EP (tp_world > 1) requires zero_u32_k so unowned pair rows in exp_outs_va never carry stale sums.
    var sc_no_zero = sc;
    sc_no_zero.zero_u32_k = null;
    try std.testing.expect(planHipSortedMoeV7(k, &w13, &w2, 768, 8, 2304, 1152, sc_no_zero) == null);
}

test "native plain8 dense/lm_head helpers classify names, headers, and shared act quant" {
    try std.testing.expect(isV7NativePlain8LmHeadName("model.llm.unembed.hi2v7blob"));
    try std.testing.expect(isV7NativePlain8LmHeadName("lm_head.hi2v7blob"));
    try std.testing.expect(!isV7NativePlain8LmHeadName("model.llm.unembed.weight"));

    try std.testing.expect(isV7NativePlain8DenseName("model.llm.layers.0.attn.wq_du.hi2v7blob"));
    try std.testing.expect(isV7NativePlain8DenseName("model.llm.layers.3.attn.wo_ud.hi2v7blob"));
    try std.testing.expect(isV7NativePlain8ColShardName("model.llm.layers.3.attn.wo_ud.hi2v7blob"));
    try std.testing.expect(!isV7NativePlain8ColShardName("model.llm.layers.3.attn.wq_du.hi2v7blob"));
    try std.testing.expect(!isV7NativePlain8DenseName("model.llm.embed.hi2v7blob"));
    try std.testing.expect(!isV7NativePlain8DenseName("L0.moe.e0.w13.hi2v7blob"));

    var hdr = std.mem.zeroes(hi2_v7.Hi2V7BlobHeader);
    hdr.uniform_cid = abi.HIX2_HI2V7_CID_PLAIN8;
    hdr.num_slices = 1;
    hdr.rot_in = 128;
    hdr.rot_out = 1;
    try std.testing.expect(isNativePlain8Header(&hdr));
    hdr.flags = abi.HIX2_HI2V7_FLAG_SOA;
    try std.testing.expect(!isNativePlain8Header(&hdr));
    hdr.flags = 0;
    hdr.k_out = 4;
    try std.testing.expect(!isNativePlain8Header(&hdr));
    hdr.k_out = 0;
    hdr.uniform_cid = 17;
    try std.testing.expect(!isNativePlain8Header(&hdr));

    var a = std.mem.zeroes(hi2_v7_loader.Hi2V7Mat);
    a.cols = 2304;
    a.rot_in = 128;
    a.col_seed = 0x1111;
    var b = a;
    try std.testing.expect(canSharePlain8ActQuant(a, b));
    b.col_seed = 0x2222;
    try std.testing.expect(!canSharePlain8ActQuant(a, b));
    b.col_seed = 0x1111;
    b.col_off = 1536;
    try std.testing.expect(!canSharePlain8ActQuant(a, b));
}
