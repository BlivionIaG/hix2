// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// Attribution:
//   Loads FITQ 2.0 directory checkpoints (`Morrowmake/fitq` FITQ 2.0 specification,
//   CC-BY-4.0 format & Apache-2.0 reference decoders) directly into Qwen4Weights
//   VRAM arenas and MoeExpertPager host/SSD slabs.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const model_config = @import("../../loader/model_config.zig");
const fitq = @import("../../loader/fitq.zig");
const fitq2 = @import("../../loader/fitq2.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const types = @import("types.zig");
const ngram = @import("ngram.zig");
const util = @import("util").common;
const weights = @import("weights.zig");
const fitq_loader = @import("fitq_loader.zig");

pub const QuantBlobShard = fitq_loader.QuantBlobShard;
const TILE_HW: u32 = 16;
const FITQ2_MAX_ROT_IN: u32 = 16384;
const FITQ2_MAX_ROT_OUT: u32 = 128;

/// Extracts the checkpoint folder from either `<dir>` or `<dir>/fitq_manifest.json`.
pub fn fitq2DirPath(path: []const u8) []const u8 {
    if (std.mem.eql(u8, path, fitq2.manifest_filename)) return ".";
    if (std.mem.endsWith(u8, path, "/" ++ fitq2.manifest_filename)) {
        return std.fs.path.dirname(path) orelse ".";
    }
    return path;
}

/// Returns true when `path` points to a FITQ 2.0 directory or `fitq_manifest.json`.
pub fn isFitq2Path(io: std.Io, path: []const u8) bool {
    if (std.mem.endsWith(u8, path, ".fitq")) return false;
    return fitq2.isDir(io, fitq2DirPath(path)) catch false;
}

const Fitq2Names = struct {
    layers: []const u8,
    experts: []const u8,
    embedding: []const u8,
    head: []const u8,

    fn fromMeta(meta: fitq2.JsonNode) !Fitq2Names {
        const nm = meta.get("names") orelse return error.BadNames;
        return .{
            .layers = (nm.get("layers") orelse return error.BadNames).string() orelse return error.BadNames,
            .experts = (nm.get("experts") orelse return error.BadNames).string() orelse return error.BadNames,
            .embedding = (nm.get("embedding") orelse return error.BadNames).string() orelse return error.BadNames,
            .head = (nm.get("head") orelse return error.BadNames).string() orelse return error.BadNames,
        };
    }
};

fn readSignWord(bytes: []const u8, word_idx: usize) u32 {
    return std.mem.readInt(u32, bytes[word_idx * 4 ..][0..4], .little);
}

fn sliceSignBitsBytes(allocator: std.mem.Allocator, src_bytes: []const u8, ranges: []const QuantBlobShard.RowRange) ![]u32 {
    const n_words = src_bytes.len / 4;
    const words = try allocator.alloc(u32, n_words);
    defer allocator.free(words);
    for (0..n_words) |wi| words[wi] = readSignWord(src_bytes, wi);
    return try fitq_loader.sliceSignBits(allocator, words, ranges);
}

fn decodeExactDataToF32Alloc(allocator: std.mem.Allocator, dtype: fitq.ExactDType, data: []const u8, elems: usize) ![]f32 {
    const bsz = dtype.byteSize();
    if (data.len < elems * bsz) return error.InvalidFitqShape;
    const out = try allocator.alloc(f32, elems);
    errdefer allocator.free(out);
    for (0..elems) |i| {
        const p = data[i * bsz ..];
        out[i] = switch (dtype) {
            .BOOL, .U8 => @floatFromInt(p[0]),
            .I8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
            .F8_E4M3 => fitq.f8E4M3ToF32(p[0]),
            .F8_E5M2 => fitq.f8E5M2ToF32(p[0]),
            .U16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
            .I16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
            .F16 => fitq.f16ToF32(std.mem.readInt(u16, p[0..2], .little)),
            .BF16 => fitq.bf16ToF32(std.mem.readInt(u16, p[0..2], .little)),
            .U32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
            .I32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
            .F32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
            .U64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
            .I64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
            .F64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, p[0..8], .little)))),
        };
    }
    return out;
}

fn decodeRecordToF32Alloc(allocator: std.mem.Allocator, c: *const fitq2.Container, rec: *const fitq2.Record) ![]f32 {
    if (rec.kind == .exact) {
        var elems: usize = 1;
        for (rec.shapeSlice()) |d| elems *= d;
        return try decodeExactDataToF32Alloc(allocator, rec.dtype orelse return error.BadDType, rec.parts.data, elems);
    }
    if (rec.kind != .@"packed" and rec.kind != .plain8) return error.UnsupportedFitqMatrixKind;
    if (rec.rank != 2) return error.InvalidFitqShape;
    const n = rec.shape[0];
    const k = rec.shape[1];
    const sign_in_bits: []const u8 = if (rec.rot_in > 1) blk: {
        const sname = rec.sign_in orelse return error.MissingFitqSignIn;
        const srec = try c.index().lookup(sname, null);
        if (srec.kind != .signs) return error.InvalidFitqSignIn;
        break :blk srec.parts.bits;
    } else &.{};
    const out_nk = try allocator.alloc(f32, n * k);
    errdefer allocator.free(out_nk);
    const scratch_f64 = try allocator.alloc(f64, n * k);
    defer allocator.free(scratch_f64);
    const streams_or_u8 = if (rec.kind == .@"packed") rec.parts.streams else rec.parts.u8;
    fitq2.decodeMatrixOriginal(
        if (rec.kind == .@"packed") rec.code2 else null,
        streams_or_u8,
        rec.parts.s_row,
        sign_in_bits,
        rec.parts.out_signs,
        n,
        k,
        rec.rot_in,
        rec.rot_out,
        rec.unit32(),
        out_nk,
        scratch_f64,
    );
    return out_nk;
}

const ResolvedFitq2Matrix = struct {
    n_full: u32,
    k_full: u32,
    row_ranges_buf: [8]QuantBlobShard.RowRange,
    row_ranges_len: usize,
    r_out: u32,
    k_lo: u32,
    k_out: u32,
    needs_reencode_plain8: bool,
    input_major: bool,
    code_id: u32,
    w_words: usize,
    unit: f32,
    unit_bits: u32,
    rot_in: u32,
    rot_out: u32,
    flags: u32,
    sign_in_name: ?[]const u8,
    s_row_bytes: []const u8,
    out_signs_bytes: []const u8,
    qdata_src_bytes: []const u8,

    fn rowRanges(self: *const ResolvedFitq2Matrix) []const QuantBlobShard.RowRange {
        return self.row_ranges_buf[0..self.row_ranges_len];
    }

    fn qdataLen(self: *const ResolvedFitq2Matrix) usize {
        if (self.code_id == abi.HIX2_FITQ_CODE_V2_PLAIN8) {
            return @as(usize, self.r_out) * self.k_out;
        }
        return (@as(usize, self.r_out) / 16) * (@as(usize, self.k_out) / 16) * self.w_words * 4;
    }

    fn effScaleLen(self: *const ResolvedFitq2Matrix) usize {
        return @as(usize, self.r_out) * 4;
    }

    fn signInLen(self: *const ResolvedFitq2Matrix) usize {
        return if (self.rot_in > 1) ((@as(usize, self.k_out) + 31) / 32) * 4 else 0;
    }

    fn outSignsLen(self: *const ResolvedFitq2Matrix) usize {
        return if (self.rot_out > 1) ((@as(usize, self.r_out) + 31) / 32) * 4 else 0;
    }

    fn toPagerLayout(self: *const ResolvedFitq2Matrix, fixed_sign_in_va: u64, omit_slab_sign_in: bool) expert_pager.FitqSliceLayout {
        return .{
            .r_total = self.r_out,
            .k_cols = self.k_out,
            .code = self.code_id,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .unit_bits = self.unit_bits,
            .fixed_sign_in_va = fixed_sign_in_va,
            .qdata_len = self.qdataLen(),
            .eff_scale_len = self.effScaleLen(),
            .sign_in_len = if (omit_slab_sign_in) 0 else self.signInLen(),
            .out_signs_len = self.outSignsLen(),
        };
    }

    fn resolve(rec: *const fitq2.Record, shard: QuantBlobShard) !ResolvedFitq2Matrix {
        if (rec.rank != 2) return error.InvalidFitqShape;
        const n_full: u32 = @intCast(rec.shape[0]);
        const k_full: u32 = @intCast(rec.shape[1]);

        var row_ranges_buf: [8]QuantBlobShard.RowRange = undefined;
        var row_ranges_len: usize = 0;
        var r_out: u32 = n_full;
        var k_lo: u32 = 0;
        var k_out: u32 = k_full;

        switch (shard) {
            .full, .expert_shard => {
                row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                row_ranges_len = 1;
            },
            .row_shard => |rs| {
                if ((rs.row_lo % TILE_HW) != 0 or (rs.row_count % TILE_HW) != 0 or rs.row_lo + rs.row_count > n_full) {
                    return error.InvalidRowSlice;
                }
                row_ranges_buf[0] = .{ .row_start = rs.row_lo, .row_count = rs.row_count };
                row_ranges_len = 1;
                r_out = rs.row_count;
            },
            .row_ranges => |rrs| {
                if (rrs.len == 0 or rrs.len > 8) return error.InvalidRowSlice;
                var sum_r: u32 = 0;
                for (rrs, 0..) |rg, idx| {
                    if ((rg.row_start % TILE_HW) != 0 or (rg.row_count % TILE_HW) != 0 or rg.row_start + rg.row_count > n_full) {
                        return error.InvalidRowSlice;
                    }
                    row_ranges_buf[idx] = rg;
                    sum_r += rg.row_count;
                }
                row_ranges_len = rrs.len;
                r_out = sum_r;
            },
            .split_half_row_shard => |shrs| {
                if ((shrs.half_rows * 2 != n_full) or (shrs.part_off % TILE_HW) != 0 or (shrs.part_len % TILE_HW) != 0 or shrs.part_off + shrs.part_len > shrs.half_rows) {
                    return error.InvalidRowSlice;
                }
                if (shrs.part_off == 0 and shrs.part_len == shrs.half_rows) {
                    row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                    row_ranges_len = 1;
                } else {
                    row_ranges_buf[0] = .{ .row_start = shrs.part_off, .row_count = shrs.part_len };
                    row_ranges_buf[1] = .{ .row_start = shrs.half_rows + shrs.part_off, .row_count = shrs.part_len };
                    row_ranges_len = 2;
                }
                r_out = shrs.part_len * 2;
            },
            .k_shard => |ks| {
                if ((ks.k_lo % TILE_HW) != 0 or (ks.k_slice % TILE_HW) != 0 or ks.k_lo + ks.k_slice > k_full) {
                    return error.InvalidKSlice;
                }
                row_ranges_buf[0] = .{ .row_start = 0, .row_count = n_full };
                row_ranges_len = 1;
                k_lo = ks.k_lo;
                k_out = ks.k_slice;
            },
        }

        if ((r_out % TILE_HW) != 0 or (k_out % TILE_HW) != 0) return error.InvalidFitqShape;

        const row_ranges = row_ranges_buf[0..row_ranges_len];
        var code_id: u32 = abi.HIX2_FITQ_CODE_V2_PLAIN8;
        var w_words: usize = 0;
        var unit: f32 = 1.0;
        var unit_bits: u32 = 0;
        var rot_in: u32 = 1;
        var rot_out: u32 = 1;
        var input_major: bool = false;
        var sign_in_name: ?[]const u8 = null;
        var s_row_bytes: []const u8 = &.{};
        var out_signs_bytes: []const u8 = &.{};
        var qdata_src_bytes: []const u8 = &.{};
        var needs_reencode = false;

        switch (rec.kind) {
            .exact => needs_reencode = true,
            .@"packed" => {
                const c2 = rec.code2 orelse return error.BadCode;
                code_id = c2.abiCode();
                w_words = c2.spec().W;
                unit = rec.unit32();
                unit_bits = @bitCast(unit);
                rot_in = @intCast(rec.rot_in);
                rot_out = @intCast(rec.rot_out);
                input_major = rec.input_major;
                sign_in_name = rec.sign_in;
                s_row_bytes = rec.parts.s_row;
                out_signs_bytes = rec.parts.out_signs;
                qdata_src_bytes = rec.parts.streams;
            },
            .plain8 => {
                code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8;
                rot_in = @intCast(rec.rot_in);
                rot_out = @intCast(rec.rot_out);
                sign_in_name = rec.sign_in;
                s_row_bytes = rec.parts.s_row;
                out_signs_bytes = rec.parts.out_signs;
                qdata_src_bytes = rec.parts.u8;
            },
            else => return error.UnsupportedFitqMatrixKind,
        }

        if (!needs_reencode) {
            const out_rot_straddle = rot_out > 1 and blk_or: {
                for (row_ranges) |rg| {
                    if ((rg.row_start % rot_out) != 0 or (rg.row_count % rot_out) != 0) break :blk_or true;
                }
                break :blk_or false;
            };
            const in_rot_straddle = rot_in > 1 and ((k_lo % rot_in) != 0 or (k_out % rot_in) != 0);
            if (rot_in > FITQ2_MAX_ROT_IN or rot_out > FITQ2_MAX_ROT_OUT or in_rot_straddle or out_rot_straddle) {
                needs_reencode = true;
                code_id = abi.HIX2_FITQ_CODE_V2_PLAIN8;
                w_words = 0;
                unit = 1.0;
                unit_bits = 0;
                rot_in = 1;
                rot_out = 1;
                input_major = false;
                sign_in_name = null;
                out_signs_bytes = &.{};
            }
        }

        var flags: u32 = abi.HIX2_FITQ_FLAG_V2;
        if (input_major and code_id != abi.HIX2_FITQ_CODE_V2_PLAIN8) flags |= abi.HIX2_FITQ_FLAG_INPUT_MAJOR;
        if (rot_out > 1) flags |= abi.HIX2_FITQ_FLAG_OUT_ROT;

        return .{
            .n_full = n_full,
            .k_full = k_full,
            .row_ranges_buf = row_ranges_buf,
            .row_ranges_len = row_ranges_len,
            .r_out = r_out,
            .k_lo = k_lo,
            .k_out = k_out,
            .needs_reencode_plain8 = needs_reencode,
            .input_major = input_major,
            .code_id = code_id,
            .w_words = w_words,
            .unit = unit,
            .unit_bits = unit_bits,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .flags = flags,
            .sign_in_name = sign_in_name,
            .s_row_bytes = s_row_bytes,
            .out_signs_bytes = out_signs_bytes,
            .qdata_src_bytes = qdata_src_bytes,
        };
    }
};

fn encodeF32SliceToPlain8Buffers(
    full_f32: []const f32,
    plan: *const ResolvedFitq2Matrix,
    q_u8_dst: []u8,
    eff_sc_dst: []u8,
) void {
    var row_dst: usize = 0;
    for (plan.rowRanges()) |rg| {
        for (0..rg.row_count) |ri| {
            const r_src = rg.row_start + ri;
            const src_row = full_f32[@as(usize, r_src) * plan.k_full + plan.k_lo ..][0..plan.k_out];
            var amax: f32 = 0.0;
            for (src_row) |v| amax = @max(amax, @abs(v));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            std.mem.writeInt(u32, eff_sc_dst[row_dst * 4 ..][0..4], @bitCast(sc), .little);
            const dst_row = q_u8_dst[row_dst * plan.k_out ..][0..plan.k_out];
            for (src_row, 0..) |v, c| {
                const q_i = @as(i32, @intFromFloat(@round(v * inv)));
                const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                dst_row[c] = @as(u8, @bitCast(clamped)) ^ 0x80;
            }
            row_dst += 1;
        }
    }
}

fn fillEffScaleBytes(plan: *const ResolvedFitq2Matrix, eff_sc_dst: []u8) !void {
    if (plan.s_row_bytes.len < @as(usize, plan.n_full) * 4 or eff_sc_dst.len != plan.effScaleLen()) {
        return error.InvalidFitqShape;
    }
    var off_dst: usize = 0;
    for (plan.rowRanges()) |rg| {
        const byte_len = @as(usize, rg.row_count) * 4;
        @memcpy(eff_sc_dst[off_dst..][0..byte_len], plan.s_row_bytes[@as(usize, rg.row_start) * 4 ..][0..byte_len]);
        off_dst += byte_len;
    }
}

fn copySignInBytes(
    allocator: std.mem.Allocator,
    c: *const fitq2.Container,
    plan: *const ResolvedFitq2Matrix,
    sign_in_dst: []u8,
) !void {
    if (plan.rot_in <= 1 or sign_in_dst.len == 0) return;
    const sname = plan.sign_in_name orelse return error.MissingFitqSignIn;
    const srec = try c.index().lookup(sname, null);
    if (srec.kind != .signs) return error.InvalidFitqSignIn;
    const sliced = try sliceSignBitsBytes(allocator, srec.parts.bits, &.{.{ .row_start = plan.k_lo, .row_count = plan.k_out }});
    defer allocator.free(sliced);
    const bytes = std.mem.sliceAsBytes(sliced);
    if (bytes.len != sign_in_dst.len) return error.InvalidFitqSigns;
    @memcpy(sign_in_dst, bytes);
}

fn copyOutSignsBytes(
    allocator: std.mem.Allocator,
    plan: *const ResolvedFitq2Matrix,
    out_signs_dst: []u8,
) !void {
    if (plan.rot_out <= 1 or out_signs_dst.len == 0) return;
    const sliced = try sliceSignBitsBytes(allocator, plan.out_signs_bytes, plan.rowRanges());
    defer allocator.free(sliced);
    const bytes = std.mem.sliceAsBytes(sliced);
    if (bytes.len != out_signs_dst.len) return error.InvalidFitqSigns;
    @memcpy(out_signs_dst, bytes);
}

fn copyQdataBytes(plan: *const ResolvedFitq2Matrix, qdata_dst: []u8) !void {
    const src = plan.qdata_src_bytes;
    const row_ranges = plan.rowRanges();
    if (plan.code_id == abi.HIX2_FITQ_CODE_V2_PLAIN8) {
        if (plan.k_lo == 0 and plan.k_out == plan.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == plan.n_full) {
            if (src.len != qdata_dst.len) return error.InvalidFitqShape;
            @memcpy(qdata_dst, src);
            return;
        }
        var row_dst: usize = 0;
        for (row_ranges) |rg| {
            for (0..rg.row_count) |ri| {
                const r_src = rg.row_start + ri;
                @memcpy(qdata_dst[row_dst * plan.k_out ..][0..plan.k_out], src[@as(usize, r_src) * plan.k_full + plan.k_lo ..][0..plan.k_out]);
                row_dst += 1;
            }
        }
        return;
    }

    const tile_bytes = plan.w_words * 4;
    const k_tiles_full: usize = plan.k_full / 16;
    const k_tiles_out: usize = plan.k_out / 16;
    const kt_lo: usize = plan.k_lo / 16;
    const n_rt_full: usize = plan.n_full / 16;
    const n_rt_out: usize = plan.r_out / 16;

    if (plan.k_lo == 0 and plan.k_out == plan.k_full and row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == plan.n_full) {
        if (src.len != qdata_dst.len) return error.InvalidFitqShape;
        @memcpy(qdata_dst, src);
        return;
    }

    if (plan.input_major) {
        // Input-major layout [k_tiles, r_tiles, W]: k_shard across all rows is a single contiguous span.
        if (row_ranges.len == 1 and row_ranges[0].row_start == 0 and row_ranges[0].row_count == plan.n_full) {
            const k_slab_bytes = n_rt_full * tile_bytes;
            @memcpy(qdata_dst, src[kt_lo * k_slab_bytes ..][0 .. k_tiles_out * k_slab_bytes]);
            return;
        }
        for (0..k_tiles_out) |kt_idx| {
            const kt_src = kt_lo + kt_idx;
            var rt_dst: usize = 0;
            for (row_ranges) |rg| {
                const rt0 = rg.row_start / 16;
                const rt_cnt = rg.row_count / 16;
                const src_off = (kt_src * n_rt_full + rt0) * tile_bytes;
                const dst_off = (kt_idx * n_rt_out + rt_dst) * tile_bytes;
                @memcpy(qdata_dst[dst_off..][0 .. rt_cnt * tile_bytes], src[src_off..][0 .. rt_cnt * tile_bytes]);
                rt_dst += rt_cnt;
            }
        }
        return;
    }

    var rt_dst: usize = 0;
    for (row_ranges) |rg| {
        const rt0 = rg.row_start / 16;
        const rt_cnt = rg.row_count / 16;
        if (plan.k_lo == 0 and plan.k_out == plan.k_full) {
            const row_tile_bytes = k_tiles_full * tile_bytes;
            @memcpy(qdata_dst[rt_dst * row_tile_bytes ..][0 .. rt_cnt * row_tile_bytes], src[rt0 * row_tile_bytes ..][0 .. rt_cnt * row_tile_bytes]);
            rt_dst += rt_cnt;
        } else {
            const copy_bytes = k_tiles_out * tile_bytes;
            for (0..rt_cnt) |tri| {
                const src_off = ((rt0 + tri) * k_tiles_full + kt_lo) * tile_bytes;
                const dst_off = rt_dst * k_tiles_out * tile_bytes;
                @memcpy(qdata_dst[dst_off..][0..copy_bytes], src[src_off..][0..copy_bytes]);
                rt_dst += 1;
            }
        }
    }
}

fn copyFitq2SliceIntoSlab(
    allocator: std.mem.Allocator,
    c: *const fitq2.Container,
    rec: *const fitq2.Record,
    plan: *const ResolvedFitq2Matrix,
    qdata_dst: []u8,
    eff_scale_dst: []u8,
    sign_in_dst: []u8,
    out_signs_dst: []u8,
) !void {
    if (plan.needs_reencode_plain8) {
        const full_f32 = try decodeRecordToF32Alloc(allocator, c, rec);
        defer allocator.free(full_f32);
        encodeF32SliceToPlain8Buffers(full_f32, plan, qdata_dst, eff_scale_dst);
        return;
    }
    try fillEffScaleBytes(plan, eff_scale_dst);
    try copySignInBytes(allocator, c, plan, sign_in_dst);
    try copyOutSignsBytes(allocator, plan, out_signs_dst);
    try copyQdataBytes(plan, qdata_dst);
}

fn quantizeRowI8WithF16Scale(row: []const f32, i8_dst: []u8) u16 {
    var amax: f32 = 0.0;
    for (row) |v| amax = @max(amax, @abs(v));
    const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
    const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
    for (row, 0..) |v, col| {
        const qi: i32 = @intFromFloat(@round(v * inv));
        const cl: i8 = @intCast(std.math.clamp(qi, -127, 127));
        i8_dst[col] = @bitCast(cl);
    }
    return @bitCast(@as(f16, @floatCast(sc)));
}

const Fitq2Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    sh: types.Qwen4ShardingPlan,
    mc: model_config.ModelConfig,
    c: *const fitq2.Container,
    names: Fitq2Names,
    arena: *arena_mod.VramArena,
    sign_cache: std.StringHashMap(arena_mod.VramSlice),
    upload_ns: u64 = 0,
    host_embed: bool = false,
    host_embed_buf: ?hal.GpuBuf = null,

    fn uploadSlice(self: *Fitq2Ctx, bytes: []const u8, alignment: usize) !arena_mod.VramSlice {
        const sl = try self.arena.alloc(@max(bytes.len, 64), alignment);
        const t0 = util.nowNs();
        if (bytes.len > 0) try self.device.copyH2D(self.arena.buf, sl.offset, bytes);
        self.upload_ns += @intCast(@max(@as(i128, 0), util.nowNs() - t0));
        return sl;
    }

    fn requireRecord(self: *const Fitq2Ctx, name: []const u8) !*const fitq2.Record {
        return try self.c.index().lookup(name, null);
    }

    fn requireFirstRecord(self: *const Fitq2Ctx, candidates: []const []const u8) ![]const u8 {
        for (candidates) |cand| {
            if (self.c.record(cand) != null) return cand;
        }
        return error.BadParts;
    }

    fn layerName(self: *const Fitq2Ctx, buf: []u8, layer_idx: usize, suffix: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}{d}.{s}", .{ self.names.layers, layer_idx, suffix });
    }

    fn decodeToF16Alloc(self: *const Fitq2Ctx, name: []const u8) ![]u16 {
        const rec = try self.requireRecord(name);
        const vals = try decodeRecordToF32Alloc(self.allocator, self.c, rec);
        defer self.allocator.free(vals);
        const out = try self.allocator.alloc(u16, vals.len);
        for (vals, 0..) |v, i| out[i] = @bitCast(@as(f16, @floatCast(v)));
        return out;
    }

    fn decodeVectorToF16Slice(self: *Fitq2Ctx, name: []const u8, elem_off: usize, elem_count: usize) !arena_mod.VramSlice {
        const f16_vals = try self.decodeToF16Alloc(name);
        defer self.allocator.free(f16_vals);
        if (elem_off + elem_count > f16_vals.len) return error.ShapeMismatch;
        return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals[elem_off..][0..elem_count]), 128);
    }

    fn uploadExactOrConvertedF16(self: *Fitq2Ctx, name: []const u8) !arena_mod.VramSlice {
        const f16_vals = try self.decodeToF16Alloc(name);
        defer self.allocator.free(f16_vals);
        return try self.uploadSlice(std.mem.sliceAsBytes(f16_vals), 128);
    }

    fn uploadExactF32Range(self: *Fitq2Ctx, name: []const u8, elem_off: usize, elem_count: usize) !arena_mod.VramSlice {
        const rec = try self.requireRecord(name);
        const vals = try decodeRecordToF32Alloc(self.allocator, self.c, rec);
        defer self.allocator.free(vals);
        if (elem_off + elem_count > vals.len) return error.ShapeMismatch;
        return try self.uploadSlice(std.mem.sliceAsBytes(vals[elem_off..][0..elem_count]), 128);
    }

    fn decodeExactI64Alloc(self: *const Fitq2Ctx, name: []const u8) ![]i64 {
        const rec = try self.requireRecord(name);
        if (rec.kind != .exact) return error.UnexpectedFitqKind;
        if ((rec.dtype orelse return error.BadDType) != .I64) return error.UnexpectedFitqDtype;
        const n = rec.parts.data.len / 8;
        const out = try self.allocator.alloc(i64, n);
        for (0..n) |i| out[i] = std.mem.readInt(i64, rec.parts.data[i * 8 ..][0..8], .little);
        return out;
    }

    fn uploadSignIn(self: *Fitq2Ctx, sign_name: ?[]const u8, k_lo: u32, k_slice: u32, rot_in: u32) !u64 {
        if (rot_in <= 1) return 0;
        const sname = sign_name orelse return error.MissingFitqSignIn;
        const srec = try self.requireRecord(sname);
        if (srec.kind != .signs) return error.InvalidFitqSignIn;
        const k_full: u32 = @intCast(srec.shape[0]);
        if (k_lo == 0 and k_slice == k_full) {
            if (self.sign_cache.get(srec.name)) |sl| return sl.va;
            const sl = try self.uploadSlice(srec.parts.bits, 64);
            try self.sign_cache.put(srec.name, sl);
            return sl.va;
        }
        const sliced = try sliceSignBitsBytes(self.allocator, srec.parts.bits, &.{.{ .row_start = k_lo, .row_count = k_slice }});
        defer self.allocator.free(sliced);
        const sl = try self.uploadSlice(std.mem.sliceAsBytes(sliced), 64);
        return sl.va;
    }

    fn uploadHcProjectionWithI8(
        self: *Fitq2Ctx,
        kind: enum { down, up },
        name: []const u8,
        want_i8: bool,
    ) !struct { f16_slice: arena_mod.VramSlice, i8_slice: arena_mod.VramSlice, sc_slice: arena_mod.VramSlice } {
        const HC: usize = @intCast(self.mc.hc_count);
        const H: usize = @intCast(self.mc.hidden_size);
        const R_hc: usize = @intCast(self.mc.hc_lowrank);
        const HCH: usize = HC * H;
        const full_f16 = try self.decodeToF16Alloc(name);
        defer self.allocator.free(full_f16);
        const raw = std.mem.sliceAsBytes(full_f16);

        var owned: ?[]u8 = null;
        defer if (owned) |b| self.allocator.free(b);
        var f16_bytes: []const u8 = undefined;
        var n_rows: usize = undefined;
        var k_cols: usize = undefined;
        switch (kind) {
            .down => {
                const R_loc: usize = if (self.sh.hc_sharded) @intCast(self.sh.hc_r_local) else R_hc;
                const row_bytes: usize = HCH * 2;
                const byte_off: usize = if (self.sh.hc_sharded) @as(usize, self.sh.hc_r_off) * row_bytes else 0;
                const byte_len: usize = R_loc * row_bytes;
                if (byte_off + byte_len > raw.len) return error.ShapeMismatch;
                f16_bytes = raw[byte_off..][0..byte_len];
                n_rows = R_loc;
                k_cols = HCH;
            },
            .up => {
                if (raw.len != HC * H * R_hc * 2) return error.ShapeMismatch;
                if (!self.sh.hc_sharded) {
                    f16_bytes = raw;
                    n_rows = HC * H;
                    k_cols = R_hc;
                } else {
                    const H_loc: usize = @intCast(self.sh.hc_h_local);
                    const chunk_bytes: usize = H_loc * R_hc * 2;
                    const src_chan_bytes: usize = H * R_hc * 2;
                    const off_bytes: usize = @as(usize, self.sh.hc_h_off) * R_hc * 2;
                    const dst = try self.allocator.alloc(u8, HC * chunk_bytes);
                    owned = dst;
                    for (0..HC) |c| {
                        @memcpy(dst[c * chunk_bytes ..][0..chunk_bytes], raw[c * src_chan_bytes + off_bytes ..][0..chunk_bytes]);
                    }
                    f16_bytes = dst;
                    n_rows = HC * H_loc;
                    k_cols = R_hc;
                }
            },
        }
        const empty = arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
        const f16_sl = try self.uploadSlice(f16_bytes, 128);
        if (!want_i8) return .{ .f16_slice = f16_sl, .i8_slice = empty, .sc_slice = empty };

        const i8_buf = try self.allocator.alloc(u8, n_rows * k_cols);
        defer self.allocator.free(i8_buf);
        const sc_buf = try self.allocator.alloc(f32, n_rows);
        defer self.allocator.free(sc_buf);
        const f16_u16 = @as([*]const u16, @ptrCast(@alignCast(f16_bytes.ptr)))[0 .. f16_bytes.len / 2];
        for (0..n_rows) |r| {
            var amax: f32 = 0.0;
            const row = f16_u16[r * k_cols ..][0..k_cols];
            for (row) |h| amax = @max(amax, @abs(fitq.f16ToF32(h)));
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            sc_buf[r] = sc;
            for (row, 0..) |h, col| {
                const q_i = @as(i32, @intFromFloat(@round(fitq.f16ToF32(h) * inv)));
                const clamped: i8 = @intCast(std.math.clamp(q_i, -127, 127));
                i8_buf[r * k_cols + col] = @bitCast(clamped);
            }
        }
        return .{
            .f16_slice = f16_sl,
            .i8_slice = try self.uploadSlice(i8_buf, 128),
            .sc_slice = try self.uploadSlice(std.mem.sliceAsBytes(sc_buf), 128),
        };
    }

    fn uploadGdnConv1dShard(self: *Fitq2Ctx, name: []const u8, kernel_size: u32) !arena_mod.VramSlice {
        const f16_vals = try self.decodeToF16Alloc(name);
        defer self.allocator.free(f16_vals);
        const bytes = std.mem.sliceAsBytes(f16_vals);
        if (self.sh.tp_world == 1) return try self.uploadSlice(bytes, 128);
        const row_bytes: usize = @as(usize, kernel_size) * 2;
        const dst = try self.allocator.alloc(u8, @as(usize, self.sh.c_gdn_local) * row_bytes);
        defer self.allocator.free(dst);
        const q_off = @as(usize, self.sh.gdn_q_row_off) * row_bytes;
        const k_off = @as(usize, self.sh.gdn_k_row_off) * row_bytes;
        const v_off = @as(usize, self.sh.gdn_v_row_off) * row_bytes;
        const q_len = @as(usize, self.sh.k_dim_local) * row_bytes;
        const v_len = @as(usize, self.sh.v_dim_local) * row_bytes;
        if (q_off + q_len > bytes.len or k_off + q_len > bytes.len or v_off + v_len > bytes.len) {
            return error.ShapeMismatch;
        }
        @memcpy(dst[0..q_len], bytes[q_off..][0..q_len]);
        @memcpy(dst[q_len..][0..q_len], bytes[k_off..][0..q_len]);
        @memcpy(dst[2 * q_len ..][0..v_len], bytes[v_off..][0..v_len]);
        return try self.uploadSlice(dst, 128);
    }

    fn v5MirrorFromFitqDesc(df: abi.Hix2FitqDesc) abi.Hix2Hi2V5Desc {
        var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
        d5.row_scale_va = df.eff_scale_va;
        d5.r_total = df.r_total;
        d5.k_cols = df.k_cols;
        d5.rot_in = @intCast(df.rot_in);
        d5.rot_out = @intCast(df.rot_out);
        return d5;
    }

    fn buildSingleMatrixDesc(self: *Fitq2Ctx, rec: *const fitq2.Record, shard: QuantBlobShard) !abi.Hix2FitqDesc {
        const plan = try ResolvedFitq2Matrix.resolve(rec, shard);
        if (plan.needs_reencode_plain8) {
            const full_f32 = try decodeRecordToF32Alloc(self.allocator, self.c, rec);
            defer self.allocator.free(full_f32);
            const q_u8 = try self.allocator.alloc(u8, plan.qdataLen());
            defer self.allocator.free(q_u8);
            const eff_bytes = try self.allocator.alloc(u8, plan.effScaleLen());
            defer self.allocator.free(eff_bytes);
            encodeF32SliceToPlain8Buffers(full_f32, &plan, q_u8, eff_bytes);
            const q_sl = try self.uploadSlice(q_u8, 64);
            const eff_sl = try self.uploadSlice(eff_bytes, 64);
            return .{
                .qdata_va = q_sl.va,
                .eff_scale_va = eff_sl.va,
                .sign_in_va = 0,
                .out_signs_va = 0,
                .r_total = plan.r_out,
                .k_cols = plan.k_out,
                .code = abi.HIX2_FITQ_CODE_V2_PLAIN8,
                .rot_in = 1,
                .rot_out = 1,
                .flags = abi.HIX2_FITQ_FLAG_V2,
                .pad = .{ 0, 0 },
            };
        }

        const q_buf = try self.allocator.alloc(u8, plan.qdataLen());
        defer self.allocator.free(q_buf);
        try copyQdataBytes(&plan, q_buf);
        const q_sl = try self.uploadSlice(q_buf, 64);

        const eff_buf = try self.allocator.alloc(u8, plan.effScaleLen());
        defer self.allocator.free(eff_buf);
        try fillEffScaleBytes(&plan, eff_buf);
        const eff_sl = try self.uploadSlice(eff_buf, 64);

        const sign_in_va = try self.uploadSignIn(plan.sign_in_name, plan.k_lo, plan.k_out, plan.rot_in);
        const out_signs_va: u64 = if (plan.rot_out > 1) blk_os: {
            const os_buf = try self.allocator.alloc(u8, plan.outSignsLen());
            defer self.allocator.free(os_buf);
            try copyOutSignsBytes(self.allocator, &plan, os_buf);
            const os_sl = try self.uploadSlice(os_buf, 64);
            break :blk_os os_sl.va;
        } else 0;

        return .{
            .qdata_va = q_sl.va,
            .eff_scale_va = eff_sl.va,
            .sign_in_va = sign_in_va,
            .out_signs_va = out_signs_va,
            .r_total = plan.r_out,
            .k_cols = plan.k_out,
            .code = plan.code_id,
            .rot_in = plan.rot_in,
            .rot_out = plan.rot_out,
            .flags = plan.flags,
            .pad = .{ plan.unit_bits, 0 },
        };
    }

    fn uploadMatrix(
        self: *Fitq2Ctx,
        name: []const u8,
        exp_rows: u32,
        exp_cols: u32,
        exact_rows: bool,
        shard: QuantBlobShard,
    ) !types.V5WeightHandle {
        const rec = try self.requireRecord(name);
        if (rec.rank != 2 or rec.shape[1] != exp_cols) return error.InvalidFitqShape;
        if (exact_rows) {
            if (rec.shape[0] != exp_rows) return error.InvalidFitqShape;
        } else if (rec.shape[0] < exp_rows) {
            return error.InvalidFitqShape;
        }
        const df = try self.buildSingleMatrixDesc(rec, shard);
        const desc_sl = try self.uploadSlice(std.mem.asBytes(&df), 64);
        return .{
            .version = .fitq,
            .blob = .{ .va = df.qdata_va, .offset = 0, .size = 0 },
            .descs = desc_sl,
            .desc0 = v5MirrorFromFitqDesc(df),
            .fitq_desc0 = df,
            .fitq_code_mask = @as(u32, 1) << @intCast(df.code),
            .fitq_has_out_rot = (df.rot_out > 1),
            .num_slices = 1,
            .needs_pair_quant = false,
        };
    }

    fn expertName(self: *const Fitq2Ctx, buf: []u8, layer_idx: usize, eid: usize, is_w13: bool) ![]const u8 {
        const leaf = if (is_w13) "gate_up" else "down";
        return std.fmt.bufPrint(buf, "{s}{d}.{s}.{d}.{s}", .{ self.names.layers, layer_idx, self.names.experts, eid, leaf });
    }

    fn initOffloadedExpertsHandle(
        self: *Fitq2Ctx,
        layer_idx: usize,
        is_w13: bool,
        shard: QuantBlobShard,
        layouts: []expert_pager.FitqExpertLayout,
    ) !types.V5WeightHandle {
        const exp_count: usize = @intCast(self.mc.n_routed_experts);
        if (layouts.len != exp_count) return error.InvalidShape;
        const host_descs = try self.allocator.alloc(abi.Hix2FitqDesc, exp_count);
        defer self.allocator.free(host_descs);
        const exp_r: u64 = if (is_w13) 2 * @as(u64, self.mc.intermediate_size) else @as(u64, self.mc.hidden_size);
        const exp_c: u64 = if (is_w13) @as(u64, self.mc.hidden_size) else @as(u64, self.mc.intermediate_size);

        var code_mask: u32 = 0;
        var has_out_rot = false;
        var shared_w13_sign_in_va: u64 = 0;
        var nbuf: [256]u8 = undefined;
        for (0..exp_count) |i| {
            const ename = try self.expertName(&nbuf, layer_idx, i, is_w13);
            const rec = try self.requireRecord(ename);
            if (rec.rank != 2 or rec.shape[0] != exp_r or rec.shape[1] != exp_c) return error.InvalidFitqShape;
            const plan = try ResolvedFitq2Matrix.resolve(rec, shard);
            const sign_in_va: u64 = if (is_w13) blk_si: {
                if (plan.rot_in <= 1) break :blk_si 0;
                if (shared_w13_sign_in_va == 0) {
                    shared_w13_sign_in_va = try self.uploadSignIn(plan.sign_in_name, plan.k_lo, plan.k_out, plan.rot_in);
                }
                break :blk_si shared_w13_sign_in_va;
            } else 0;

            if (is_w13 and i > 0 and plan.rot_in != host_descs[0].rot_in) {
                return error.UnsupportedFitqRotationBlock;
            }
            if (plan.rot_out > 1) has_out_rot = true;
            host_descs[i] = .{
                .qdata_va = 0,
                .eff_scale_va = 0,
                .sign_in_va = sign_in_va,
                .out_signs_va = 0,
                .r_total = plan.r_out,
                .k_cols = plan.k_out,
                .code = plan.code_id,
                .rot_in = plan.rot_in,
                .rot_out = plan.rot_out,
                .flags = plan.flags,
                .pad = .{ plan.unit_bits, 0 },
            };
            code_mask |= @as(u32, 1) << @intCast(plan.code_id);
            if (is_w13) {
                layouts[i].w13 = plan.toPagerLayout(sign_in_va, true);
            } else {
                layouts[i].w2 = plan.toPagerLayout(0, false);
            }
        }
        const descs_sl = try self.uploadSlice(std.mem.sliceAsBytes(host_descs), 64);
        const d0 = host_descs[0];
        return .{
            .version = .fitq,
            .blob = .{ .va = 0, .offset = 0, .size = 0 },
            .descs = descs_sl,
            .desc0 = v5MirrorFromFitqDesc(d0),
            .fitq_desc0 = d0,
            .fitq_code_mask = code_mask,
            .fitq_has_out_rot = has_out_rot,
            .num_slices = @intCast(exp_count),
            .needs_pair_quant = false,
        };
    }

    fn uploadExperts(self: *Fitq2Ctx, layer_idx: usize, is_w13: bool, shard: QuantBlobShard) !types.V5WeightHandle {
        const total_exp: u32 = self.mc.n_routed_experts;
        var ep_world: u32 = 1;
        var ep_rank: u32 = 0;
        var exp_count: u32 = total_exp;
        if (shard == .expert_shard) {
            const es = shard.expert_shard;
            if (es.ep_world > 1) {
                if ((total_exp % es.ep_world) != 0) return error.InvalidShape;
                ep_world = es.ep_world;
                ep_rank = es.ep_rank;
                exp_count = total_exp / es.ep_world;
            }
        }
        const host_descs = try self.allocator.alloc(abi.Hix2FitqDesc, exp_count);
        defer self.allocator.free(host_descs);
        const exp_r: u64 = if (is_w13) 2 * @as(u64, self.mc.intermediate_size) else @as(u64, self.mc.hidden_size);
        const exp_c: u64 = if (is_w13) @as(u64, self.mc.hidden_size) else @as(u64, self.mc.intermediate_size);

        var code_mask: u32 = 0;
        var has_out_rot = false;
        var nbuf: [256]u8 = undefined;
        for (0..exp_count) |i| {
            const eid: u32 = @as(u32, @intCast(i)) * ep_world + ep_rank;
            const ename = try self.expertName(&nbuf, layer_idx, eid, is_w13);
            const rec = try self.requireRecord(ename);
            if (rec.rank != 2 or rec.shape[0] != exp_r or rec.shape[1] != exp_c) return error.InvalidFitqShape;
            const df = try self.buildSingleMatrixDesc(rec, shard);
            if (is_w13 and i > 0 and (df.rot_in != host_descs[0].rot_in or df.sign_in_va != host_descs[0].sign_in_va)) {
                return error.UnsupportedFitqRotationBlock;
            }
            if (df.rot_out > 1) has_out_rot = true;
            host_descs[i] = df;
            code_mask |= @as(u32, 1) << @intCast(df.code);
        }
        const descs_sl = try self.uploadSlice(std.mem.sliceAsBytes(host_descs), 64);
        const d0 = host_descs[0];
        return .{
            .version = .fitq,
            .blob = .{ .va = d0.qdata_va, .offset = 0, .size = 0 },
            .descs = descs_sl,
            .desc0 = v5MirrorFromFitqDesc(d0),
            .fitq_desc0 = d0,
            .fitq_code_mask = code_mask,
            .fitq_has_out_rot = has_out_rot,
            .num_slices = exp_count,
            .needs_pair_quant = false,
        };
    }

    const EmbedSlices = struct { i8_sl: arena_mod.VramSlice, sc_sl: arena_mod.VramSlice };

    fn uploadEmbedBytes(self: *Fitq2Ctx, i8_bytes: []const u8, sc_bytes: []const u8) !EmbedSlices {
        if (!self.host_embed) {
            return .{
                .i8_sl = try self.uploadSlice(i8_bytes, 128),
                .sc_sl = try self.uploadSlice(sc_bytes, 128),
            };
        }
        const i8_aligned = std.mem.alignForward(usize, @max(i8_bytes.len, 64), 128);
        const total_host = std.mem.alignForward(usize, i8_aligned + @max(sc_bytes.len, 64), 4096);
        const hbuf = try self.device.allocMem(self.dev_idx, total_host, .host_pinned);
        errdefer self.device.freeMem(hbuf);
        try self.device.copyH2D(hbuf, 0, i8_bytes);
        try self.device.copyH2D(hbuf, i8_aligned, sc_bytes);
        self.host_embed_buf = hbuf;
        return .{
            .i8_sl = .{ .va = hbuf.va, .offset = 0, .size = i8_bytes.len },
            .sc_sl = .{ .va = hbuf.va + i8_aligned, .offset = i8_aligned, .size = sc_bytes.len },
        };
    }

    fn uploadEmbed(self: *Fitq2Ctx, name: []const u8) !EmbedSlices {
        const rec = try self.requireRecord(name);
        if (rec.rank != 2) return error.InvalidFitqShape;
        const rows: usize = rec.shape[0];
        const d: usize = rec.shape[1];
        if (rows < self.mc.vocab_size or d != self.mc.hidden_size) return error.InvalidFitqShape;

        if (rec.kind == .plain8 and rec.rot_in == 1 and rec.rot_out == 1) {
            const i8_buf = try self.allocator.alloc(u8, rows * d);
            defer self.allocator.free(i8_buf);
            for (rec.parts.u8[0 .. rows * d], 0..) |u, idx| i8_buf[idx] = u ^ 0x80;
            const sc_buf = try self.allocator.alloc(u16, rows);
            defer self.allocator.free(sc_buf);
            for (0..rows) |r| {
                const sr: f32 = @bitCast(readSignWord(rec.parts.s_row, r));
                sc_buf[r] = @bitCast(@as(f16, @floatCast(sr)));
            }
            return try self.uploadEmbedBytes(i8_buf, std.mem.sliceAsBytes(sc_buf));
        }

        const f32_all = try decodeRecordToF32Alloc(self.allocator, self.c, rec);
        defer self.allocator.free(f32_all);
        const i8_buf = try self.allocator.alloc(u8, rows * d);
        defer self.allocator.free(i8_buf);
        const sc_buf = try self.allocator.alloc(u16, rows);
        defer self.allocator.free(sc_buf);
        for (0..rows) |r| {
            sc_buf[r] = quantizeRowI8WithF16Scale(f32_all[r * d ..][0..d], i8_buf[r * d ..][0..d]);
        }
        return try self.uploadEmbedBytes(i8_buf, std.mem.sliceAsBytes(sc_buf));
    }
};

fn isFitq2RoutedExpertRecord(names: *const Fitq2Names, rec: *const fitq2.Record) bool {
    if (std.mem.eql(u8, rec.role, "experts")) return true;
    if (std.mem.startsWith(u8, rec.name, names.layers)) {
        const rest = rec.name[names.layers.len..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot1| {
            const after_l = rest[dot1 + 1 ..];
            if (std.mem.startsWith(u8, after_l, names.experts)) {
                const after_exp = after_l[names.experts.len..];
                if (after_exp.len > 0 and after_exp[0] == '.' and
                    (std.mem.endsWith(u8, after_exp, ".gate_up") or std.mem.endsWith(u8, after_exp, ".down")))
                {
                    return true;
                }
            }
        }
    }
    return false;
}

const Fitq2LayerCopyCtx = struct {
    allocator: std.mem.Allocator,
    c: *const fitq2.Container,
    names: Fitq2Names,
    layer_idx: usize,
    w13_shard: QuantBlobShard,
    w2_shard: QuantBlobShard,

    fn copy(
        ctx_ptr: *const anyopaque,
        eid: usize,
        is_w13: bool,
        qdata_dst: []u8,
        eff_scale_dst: []u8,
        sign_in_dst: []u8,
        out_signs_dst: []u8,
    ) anyerror!void {
        const self: *const @This() = @ptrCast(@alignCast(ctx_ptr));
        var nbuf: [256]u8 = undefined;
        const leaf = if (is_w13) "gate_up" else "down";
        const ename = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.{s}", .{
            self.names.layers,
            self.layer_idx,
            self.names.experts,
            eid,
            leaf,
        });
        const rec = try self.c.index().lookup(ename, null);
        const shard = if (is_w13) self.w13_shard else self.w2_shard;
        const plan = try ResolvedFitq2Matrix.resolve(rec, shard);
        try copyFitq2SliceIntoSlab(
            self.allocator,
            self.c,
            rec,
            &plan,
            qdata_dst,
            eff_scale_dst,
            sign_in_dst,
            out_signs_dst,
        );
    }
};

fn headerRecordBytes(rec: *const fitq2.Record) u64 {
    return switch (rec.kind) {
        .@"packed" => blk: {
            const c2 = rec.code2 orelse return 0;
            const n: u64 = rec.shape[0];
            const k: u64 = rec.shape[1];
            const qbytes = (n / 16) * (k / 16) * @as(u64, c2.spec().W) * 4;
            const sbytes = n * 4;
            const osbytes: u64 = if (rec.rot_out > 1) ((n + 31) / 32) * 4 else 0;
            break :blk qbytes + sbytes + osbytes;
        },
        .plain8 => blk: {
            const n: u64 = rec.shape[0];
            const k: u64 = rec.shape[1];
            const osbytes: u64 = if (rec.rot_out > 1) ((n + 31) / 32) * 4 else 0;
            break :blk n * k + n * 4 + osbytes;
        },
        .exact => blk: {
            var elems: u64 = 1;
            for (rec.shapeSlice()) |d| elems *= @intCast(d);
            const bsz: u64 = if (rec.dtype) |dt| dt.byteSize() else 0;
            break :blk elems * bsz;
        },
        .signs => ((@as(u64, rec.shape[0]) + 31) / 32) * 4,
        else => 0,
    };
}

pub fn measureFitq2PageBytesPerLayer(
    allocator: std.mem.Allocator,
    head: *const fitq2.Head,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
) ![]usize {
    const names = try Fitq2Names.fromMeta(head.meta);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const pb_per_layer = try allocator.alloc(usize, num_layers);
    errdefer allocator.free(pb_per_layer);
    const layouts = try allocator.alloc(expert_pager.FitqExpertLayout, n_exp);
    defer allocator.free(layouts);

    const idx = head.index();
    var nbuf: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const shards = fitq_loader.fitqMoeShardsForLayer(mc, sh, l);
        for (0..n_exp) |e| {
            const name13 = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.gate_up", .{ names.layers, l, names.experts, e });
            const rec13 = try idx.lookup(name13, null);
            const plan13 = try ResolvedFitq2Matrix.resolve(rec13, shards.w13);

            const name2 = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.{d}.down", .{ names.layers, l, names.experts, e });
            const rec2 = try idx.lookup(name2, null);
            const plan2 = try ResolvedFitq2Matrix.resolve(rec2, shards.w2);

            layouts[e] = .{
                .w13 = plan13.toPagerLayout(0, true),
                .w2 = plan2.toPagerLayout(0, false),
            };
        }
        pb_per_layer[l] = try expert_pager.computeFitqLayerPageBytes(layouts);
    }
    return pb_per_layer;
}

fn estimateFitq2ArenaBytes(
    head: *const fitq2.Head,
    mc: *const model_config.ModelConfig,
    sh: types.Qwen4ShardingPlan,
    tp_world: u32,
    offload_moe: bool,
) !u64 {
    const names = try Fitq2Names.fromMeta(head.meta);
    var payload_sum: u64 = 0;
    var extra_bytes: u64 = 0;
    var n_matrices: u64 = 0;
    for (head.records) |rec| {
        if (std.mem.eql(u8, rec.role, "vision") or std.mem.eql(u8, rec.role, "table") or
            std.mem.eql(u8, rec.role, "mtp") or std.mem.eql(u8, rec.role, "drafter"))
        {
            continue;
        }
        const is_exp = isFitq2RoutedExpertRecord(&names, &rec);
        if (offload_moe and is_exp) continue;
        const rec_bytes = headerRecordBytes(&rec);
        if (rec.kind == .@"packed" and rec.rank == 2 and
            (rec.rot_in > FITQ2_MAX_ROT_IN or rec.rot_out > FITQ2_MAX_ROT_OUT or (tp_world > 1 and !sh.moe_ep and is_exp)))
        {
            const exp_bytes = @as(u64, rec.shape[0]) * @as(u64, rec.shape[1]) + @as(u64, rec.shape[0]) * 4;
            payload_sum += @max(rec_bytes, exp_bytes);
        } else {
            payload_sum += rec_bytes;
        }
        if (rec.kind == .@"packed" or rec.kind == .plain8) {
            n_matrices += 1;
        } else if (rec.kind == .exact and rec.rank == 2) {
            extra_bytes += @as(u64, rec.shape[0]) * 4;
            n_matrices += 1;
        }
    }
    const w: u64 = @max(@as(u64, 1), tp_world);
    const base_tp = (payload_sum + extra_bytes) / w + payload_sum / 4;
    const hc_bytes = @as(u64, mc.num_hidden_layers) * 2 * @as(u64, mc.hc_count) * @as(u64, mc.hidden_size) * @as(u64, mc.hc_lowrank) * 4;
    const emb_extra = @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4;
    const sign_bytes: u64 = @as(u64, mc.hidden_size) / 4 * 256;
    const desc_bytes: u64 = (n_matrices + @as(u64, mc.num_hidden_layers) * @as(u64, mc.n_routed_experts) * 2 + 64) * 128;
    return @max(base_tp + hc_bytes + emb_extra + sign_bytes + desc_bytes + 64 * 1024 * 1024, 64 * 1024 * 1024);
}

fn openFitq2HeaderAndConfig(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
) !struct { hdr: fitq2.Header, mc: model_config.ModelConfig } {
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const dir_path = fitq2DirPath(fitq2_path);
    var hdr = try fitq2.readHeader(allocator, io, dir_path, null);
    errdefer hdr.deinit();

    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    return .{ .hdr = hdr, .mc = mc };
}

pub fn readFitq2PageBytesPerLayer(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    tp_rank: u32,
) !?[]usize {
    if (mc.n_routed_experts == 0) return null;
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, tp_rank, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    return try measureFitq2PageBytesPerLayer(allocator, &opened.hdr.head, mc, sh_off);
}

pub fn computeFitq2ColdRamNoSpillBytes(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    mc: *const model_config.ModelConfig,
    tp_world: u32,
    moe_offload_vram_mb: usize,
    min_slots_per_layer: usize,
    non_inclusive: bool,
) !?u64 {
    if (mc.n_routed_experts == 0) return null;
    const w: u32 = @max(@as(u32, 1), tp_world);
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();

    var max_cold_bytes: ?u64 = null;
    for (0..w) |r| {
        const sh_off = try types.Qwen4ShardingPlan.initWithOptions(mc, w, @intCast(r), .{
            .allow_hc_shard = true,
            .allow_moe_ep = false,
        });
        const pb_per_layer = try measureFitq2PageBytesPerLayer(allocator, &opened.hdr.head, mc, sh_off);
        defer allocator.free(pb_per_layer);
        const rank_cold = try expert_pager.MoeExpertPager.computeColdRamNoSpillBytes(
            allocator,
            pb_per_layer.len,
            @intCast(mc.n_routed_experts),
            pb_per_layer,
            .{
                .vram_budget_mb = moe_offload_vram_mb,
                .min_slots_per_layer = @max(@as(usize, 1), min_slots_per_layer),
                .non_inclusive = non_inclusive,
            },
        );
        max_cold_bytes = if (max_cold_bytes) |cur| @max(cur, rank_cold) else rank_cold;
    }
    return max_cold_bytes;
}

pub fn readFitq2VramInfo(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    tp_world: u32,
) !weights.PackVramInfo {
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    try weights.validateQwen4LoadInvariants(&opened.mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh_full = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = false,
        .allow_moe_ep = types.Qwen4ShardingPlan.resolveAllowMoeEp(&opened.mc, w),
    });
    const sh_off = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = false,
    });
    const full_bytes = try estimateFitq2ArenaBytes(&opened.hdr.head, &opened.mc, sh_full, w, false);
    const off_bytes = @min(full_bytes, try estimateFitq2ArenaBytes(&opened.hdr.head, &opened.mc, sh_off, w, true));
    const min_moe_pool_per_slot_bytes: u64 = if (opened.mc.n_routed_experts > 0) blk_min: {
        const pb_per_layer = measureFitq2PageBytesPerLayer(allocator, &opened.hdr.head, &opened.mc, sh_off) catch break :blk_min 0;
        defer allocator.free(pb_per_layer);
        var max_pb: u64 = 0;
        for (pb_per_layer) |pb| max_pb = @max(max_pb, pb);
        break :blk_min @as(u64, pb_per_layer.len) * max_pb;
    } else 0;
    const min_moe_top_k: u64 = @max(@as(u64, 1), @min(@as(u64, @intCast(@max(opened.mc.n_routed_experts, 1))), @as(u64, @intCast(opened.mc.allocMoeTopk()))));
    const emb_est_bytes: u64 = @as(u64, opened.mc.vocab_size) * @as(u64, opened.mc.hidden_size) + @as(u64, opened.mc.vocab_size) * 4;
    return .{
        .mc = opened.mc,
        .full_weights_bytes = full_bytes,
        .offloaded_weights_bytes = off_bytes,
        .embed_bytes = emb_est_bytes,
        .min_moe_pool_bytes = min_moe_pool_per_slot_bytes * min_moe_top_k,
        .min_moe_pool_per_slot_bytes = min_moe_pool_per_slot_bytes,
        .has_mtp = false,
    };
}

pub fn estimateServingVramFromFitq2Tp(
    allocator: std.mem.Allocator,
    fitq2_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !types.Qwen4VramEstimate {
    var opened = try openFitq2HeaderAndConfig(allocator, fitq2_path);
    defer opened.hdr.deinit();
    try weights.validateQwen4LoadInvariants(&opened.mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const offload_moe = (moe_offload_vram_mb > 0);
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&opened.mc, w, 0, .{
        .allow_hc_shard = offload_moe,
        .allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&opened.mc, w),
    });
    const w_bytes = (try estimateFitq2ArenaBytes(&opened.hdr.head, &opened.mc, sh, w, offload_moe)) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    return try weights.estimateServingVramFromConfig(&opened.mc, w_bytes, max_seq, max_chunk, kv_mode, w, false);
}

pub fn initFromFitq2ShardedEx(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    fitq2_path: []const u8,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    tp_rank: u32,
) !weights.Qwen4Weights {
    const t_total0 = util.nowNs();
    const t_open0 = util.nowNs();
    var threaded = std.Io.Threaded.init_single_threaded;
    const io = threaded.io();
    const dir_path = fitq2DirPath(fitq2_path);
    const skip_tsha = if (std.c.getenv("HIX2_FITQ_VERIFY_SHA256")) |v|
        std.mem.eql(u8, std.mem.sliceTo(v, 0), "0")
    else
        false;
    var c = try fitq2.open(allocator, io, dir_path, .{
        .check_config = true,
        .verify_payload = (tp_rank == 0) and !skip_tsha,
    });
    defer c.close();

    const names = try Fitq2Names.fromMeta(c.head.meta);
    var mc = (try model_config.loadFromDir(allocator, io, dir_path)) orelse return error.MissingConfigJson;
    mc.quant_format = .fitq;
    mc.quant_version = 2;
    try weights.validateQwen4LoadInvariants(&mc);
    mc.moe_topk_override = cfg.moe_topk_override;
    mc.moe_token_alpha = cfg.moe_token_alpha;
    try mc.validateMoeTopkOverride();

    const offload_moe = cfg.moeOffloadEnabled();
    if (cfg.ple_storage == .disk) return error.UnsupportedQuantMethod;
    if (cfg.mtp_model_path != null or cfg.speculator_mode == .mtp) return error.UnsupportedQuantMethod;
    const allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&mc, tp_world);
    const allow_hc_shard = cfg.hc_sharded_opt orelse offload_moe;
    const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_world, tp_rank, .{
        .allow_hc_shard = allow_hc_shard,
        .allow_moe_ep = allow_moe_ep,
    });
    if (tp_rank == 0 and tp_world > 1) {
        std.log.info(
            "qwen4 fitq2 tp sharding: world={d} moe_ep={} ep_experts={d}/{d} inter_local={d} hc_sharded={}",
            .{ tp_world, sh.moe_ep, sh.n_routed_experts_local, mc.n_routed_experts, sh.inter_local, sh.hc_sharded },
        );
    }

    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const pb_per_layer: ?[]usize = if (offload_moe)
        try measureFitq2PageBytesPerLayer(allocator, &c.head, &mc, sh)
    else
        null;
    defer if (pb_per_layer) |pb| allocator.free(pb);

    const pager_cfg_plan = fitq_loader.buildFitqMoeOffloadConfig(
        dev_idx,
        mem_kind,
        cfg,
        @max(@as(usize, 1), @as(usize, @intCast(mc.allocMoeTopk()))),
    );
    const moe_planned_ram_bytes: u64 = if (pb_per_layer) |pb|
        try expert_pager.MoeExpertPager.computePlannedRamBytes(
            allocator,
            num_layers,
            @intCast(mc.n_routed_experts),
            pb,
            pager_cfg_plan,
        )
    else
        0;
    var ple_total_bytes_est: u64 = 0;
    if (tp_rank == 0) {
        for (c.records()) |rec| {
            if (std.mem.indexOf(u8, rec.name, ".ple.ple_embedding.ngram_embedding.shard_") != null) {
                if (rec.kind == .plain8) {
                    ple_total_bytes_est += rec.parts.u8.len + rec.parts.s_row.len;
                } else if (rec.rank == 2) {
                    ple_total_bytes_est += @as(u64, rec.shape[0]) * (@as(u64, rec.shape[1]) + 2);
                }
            }
        }
    }
    const ple_reserved_ram_bytes: u64 =
        moe_planned_ram_bytes +
        @as(u64, cfg.kv_offload_ram_mb) * 1024 * 1024 +
        (if (offload_moe and cfg.moe_offload_disk_path != null) @as(u64, 4) * 1024 * 1024 * 1024 else 0);
    const ple_mode_est = ngram.resolvePleStorageModeEx(cfg.ple_storage, ple_total_bytes_est, ple_reserved_ram_bytes);
    if (tp_rank == 0 and cfg.ple_storage == .auto and ple_total_bytes_est > 0 and ple_mode_est == .disk) {
        std.log.warn(
            "fitq2_loader: ple_storage=auto resolved to disk (ple_mib={d} reserved_mib={d}), keeping PLE in RAM",
            .{ ple_total_bytes_est / (1024 * 1024), ple_reserved_ram_bytes / (1024 * 1024) },
        );
    }

    const emb_fitq_bytes: u64 = if (cfg.host_embed)
        @as(u64, mc.vocab_size) * @as(u64, mc.hidden_size) + @as(u64, mc.vocab_size) * 4
    else
        0;
    const vram_bytes = (try estimateFitq2ArenaBytes(&c.head, &mc, sh, tp_world, offload_moe)) -| emb_fitq_bytes;
    var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
    errdefer weights_arena.deinit(device);

    var q_copy: ?hal.QueueHandle = null;
    var ep_opt: ?expert_pager.MoeExpertPager = null;
    errdefer {
        if (ep_opt) |*ep| ep.deinit();
        if (q_copy) |qc| device.destroyQueue(qc);
    }
    if (pb_per_layer) |pb| {
        const qc = try device.createQueue(dev_idx, .normal);
        q_copy = qc;
        ep_opt = try expert_pager.MoeExpertPager.initStaged(
            allocator,
            device,
            qc,
            num_layers,
            @intCast(mc.n_routed_experts),
            pb,
            pager_cfg_plan,
        );
    }

    const layer_layouts: []expert_pager.FitqExpertLayout = if (offload_moe)
        try allocator.alloc(expert_pager.FitqExpertLayout, @intCast(mc.n_routed_experts))
    else
        &.{};
    defer if (layer_layouts.len > 0) allocator.free(layer_layouts);

    const layers = try allocator.alloc(types.LayerWeights, num_layers);
    errdefer allocator.free(layers);

    var ctx = Fitq2Ctx{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .sh = sh,
        .mc = mc,
        .c = &c,
        .names = names,
        .arena = &weights_arena,
        .sign_cache = std.StringHashMap(arena_mod.VramSlice).init(allocator),
        .host_embed = cfg.host_embed,
    };
    defer ctx.sign_cache.deinit();
    errdefer if (ctx.host_embed_buf) |hb| device.freeMem(hb);

    const emb = try ctx.uploadEmbed(names.embedding);
    const f_norm_name = try ctx.requireFirstRecord(&.{
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.norm.weight",
        "model.norm.weight",
        "final_hc.norm",
    });
    const f_down_name = try ctx.requireFirstRecord(&.{
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "final_hc.down",
    });
    const f_up_name = try ctx.requireFirstRecord(&.{
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        "final_hc.up",
    });
    const final_hc_norm = try ctx.uploadExactOrConvertedF16(f_norm_name);
    const final_hc_down = (try ctx.uploadHcProjectionWithI8(.down, f_down_name, false)).f16_slice;
    const final_hc_up = (try ctx.uploadHcProjectionWithI8(.up, f_up_name, false)).f16_slice;

    const lm_head = try ctx.uploadMatrix(names.head, mc.vocab_size, mc.hidden_size, false, .{
        .row_shard = .{ .row_lo = sh.lm_block_lo * 64, .row_count = sh.vocab_local },
    });

    var num_ple_layers: usize = 0;
    var ple_total_bytes: u64 = 0;
    var num_gdn_layers: usize = 0;
    var num_qsa_layers: usize = 0;
    var loaded_layers: usize = 0;
    errdefer {
        for (layers[0..loaded_layers]) |*lw| {
            if (lw.ple) |*p| fitq_loader.freePleWeights(allocator, p);
        }
    }

    const H: usize = @intCast(mc.hidden_size);
    const n_parts: usize = @intCast(mc.split_ngram_parts);
    var nbuf: [256]u8 = undefined;

    for (0..num_layers) |l| {
        var lw: types.LayerWeights = undefined;
        lw.ple = null;
        lw.ple_idx = 0;
        var layer_committed = false;
        errdefer if (!layer_committed) {
            if (lw.ple) |*p| fitq_loader.freePleWeights(allocator, p);
        };

        if (mc.isPleLayer(@intCast(l))) {
            var ple_owned = false;
            const mults = try ctx.decodeExactI64Alloc(try ctx.layerName(&nbuf, l, "ple.ple_embedding.layer_multipliers"));
            errdefer if (!ple_owned) allocator.free(mults);
            const offs = try ctx.decodeExactI64Alloc(try ctx.layerName(&nbuf, l, "ple.ple_embedding.ngram_heads_offsets"));
            errdefer if (!ple_owned) allocator.free(offs);
            const vszs = try ctx.decodeExactI64Alloc(try ctx.layerName(&nbuf, l, "ple.ple_embedding.ngram_heads_vocab_sizes"));
            errdefer if (!ple_owned) allocator.free(vszs);

            if (offs.len == 0 or vszs.len != offs.len) return error.InvalidFitqShape;
            for (vszs) |vs| if (vs <= 0) return error.InvalidFitqShape;
            const head_dim: u32 = if (mults.len > 0) mc.ple_embed_dim / @as(u32, @intCast(offs.len)) else 128;
            const spec = ngram.computeTableSpec(vszs, @intCast(n_parts), mc.make_ngram_vocab_size_divisible_by, head_dim);

            var views = try allocator.alloc(ngram.ShardInt8View, if (tp_rank > 0) 0 else n_parts);
            errdefer if (!ple_owned) allocator.free(views);
            var i8_allocs = try allocator.alloc([]align(64) u8, if (tp_rank > 0) 0 else n_parts);
            errdefer if (!ple_owned) allocator.free(i8_allocs);
            var sc_allocs = try allocator.alloc([]align(64) u8, if (tp_rank > 0) 0 else n_parts);
            errdefer if (!ple_owned) allocator.free(sc_allocs);

            var loaded_sh: usize = 0;
            errdefer if (!ple_owned) {
                for (0..loaded_sh) |si| {
                    allocator.free(i8_allocs[si]);
                    allocator.free(sc_allocs[si]);
                }
            };
            if (tp_rank == 0) {
                for (0..n_parts) |s| {
                    const sname = try std.fmt.bufPrint(&nbuf, "{s}{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ names.layers, l, s });
                    const srec = try ctx.requireRecord(sname);
                    if (srec.rank != 2 or srec.shape[0] == 0 or srec.shape[1] != head_dim) return error.InvalidFitqShape;
                    const rows: usize = srec.shape[0];
                    const i8_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * head_dim);
                    errdefer allocator.free(i8_buf);
                    const sc_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), rows * 2);
                    errdefer allocator.free(sc_buf);

                    if (srec.kind == .plain8 and srec.rot_in == 1 and srec.rot_out == 1) {
                        for (srec.parts.u8[0 .. rows * head_dim], 0..) |b, idx| i8_buf[idx] = b ^ 0x80;
                        const sc_u16 = @as([*]u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows];
                        for (0..rows) |r| {
                            const sr: f32 = @bitCast(readSignWord(srec.parts.s_row, r));
                            sc_u16[r] = @bitCast(@as(f16, @floatCast(sr)));
                        }
                    } else {
                        const f32_rows = try decodeRecordToF32Alloc(allocator, &c, srec);
                        defer allocator.free(f32_rows);
                        const sc_u16 = @as([*]u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows];
                        for (0..rows) |r| {
                            sc_u16[r] = quantizeRowI8WithF16Scale(f32_rows[r * head_dim ..][0..head_dim], i8_buf[r * head_dim ..][0..head_dim]);
                        }
                    }
                    i8_allocs[s] = i8_buf;
                    sc_allocs[s] = sc_buf;
                    loaded_sh = s + 1;
                    ple_total_bytes += i8_buf.len + sc_buf.len;
                    views[s] = .{
                        .rows = rows,
                        .row_i8 = @as([*]const i8, @ptrCast(i8_buf.ptr))[0..i8_buf.len],
                        .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows],
                    };
                }
            }

            lw.ple = .{
                .key_proj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.key_proj.weight")),
                .value_proj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.value_proj.weight")),
                .norm_key = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_key.weight")),
                .norm_query = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_query.weight")),
                .norm_conv = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.norm_conv.weight")),
                .conv1d = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "ple.conv1d.weight")),
                .layer_multipliers = mults,
                .ngram_offsets = offs,
                .ngram_vocab_sizes = vszs,
                .ngram_spec = spec,
                .ngram_backing = .{ .ram = .{ .views = views, .i8_allocs = i8_allocs, .scale_allocs = sc_allocs } },
            };
            ple_owned = true;
            lw.ple_idx = num_ple_layers;
            num_ple_layers += 1;
        }

        const attn_hc_down = try ctx.uploadHcProjectionWithI8(.down, try ctx.layerName(&nbuf, l, "attn_hyper_connection.input_mix_weight_down.weight"), true);
        const attn_hc_up = try ctx.uploadHcProjectionWithI8(.up, try ctx.layerName(&nbuf, l, "attn_hyper_connection.input_mix_weight_up.weight"), true);
        lw.attn_hc = .{
            .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "attn_hyper_connection.hc_norm.weight")),
            .down = attn_hc_down.f16_slice,
            .down_i8 = attn_hc_down.i8_slice,
            .down_sc = attn_hc_down.sc_slice,
            .up = attn_hc_up.f16_slice,
            .up_i8 = attn_hc_up.i8_slice,
            .up_sc = attn_hc_up.sc_slice,
            .inj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "attn_hyper_connection.block_inject_weight.weight")),
        };

        const mlp_hc_down = try ctx.uploadHcProjectionWithI8(.down, try ctx.layerName(&nbuf, l, "mlp_hyper_connection.input_mix_weight_down.weight"), true);
        const mlp_hc_up = try ctx.uploadHcProjectionWithI8(.up, try ctx.layerName(&nbuf, l, "mlp_hyper_connection.input_mix_weight_up.weight"), true);
        lw.mlp_hc = .{
            .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp_hyper_connection.hc_norm.weight")),
            .down = mlp_hc_down.f16_slice,
            .down_i8 = mlp_hc_down.i8_slice,
            .down_sc = mlp_hc_down.sc_slice,
            .up = mlp_hc_up.f16_slice,
            .up_i8 = mlp_hc_up.i8_slice,
            .up_sc = mlp_hc_up.sc_slice,
            .inj = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp_hyper_connection.block_inject_weight.weight")),
        };

        if (!mc.isFullAttnLayer(@intCast(l))) {
            const gdn_k_dim = mc.linear_num_key_heads * mc.linear_key_head_dim;
            const gdn_v_dim = mc.linear_num_value_heads * mc.linear_value_head_dim;
            const qkv_ranges = [_]QuantBlobShard.RowRange{
                .{ .row_start = sh.gdn_q_row_off, .row_count = sh.k_dim_local },
                .{ .row_start = sh.gdn_k_row_off, .row_count = sh.k_dim_local },
                .{ .row_start = sh.gdn_v_row_off, .row_count = sh.v_dim_local },
            };
            const hv_off: usize = sh.gdn_hv_lo;
            const hv_loc: usize = sh.h_v_local;
            lw.attn = .{ .gdn = .{
                .qkv = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_qkv.weight"), 2 * gdn_k_dim + gdn_v_dim, mc.hidden_size, true, .{ .row_ranges = &qkv_ranges }),
                .z = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_z.weight"), gdn_v_dim, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.gdn_z_row_off, .row_count = sh.v_dim_local } }),
                .out = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "linear_attn.out_proj.weight"), mc.hidden_size, gdn_v_dim, true, .{ .k_shard = .{ .k_lo = sh.gdn_out_k_lo, .k_slice = sh.v_dim_local } }),
                .in_proj_a = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_a.weight"), hv_off * H, hv_loc * H),
                .in_proj_b = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.in_proj_b.weight"), hv_off * H, hv_loc * H),
                .conv1d = try ctx.uploadGdnConv1dShard(try ctx.layerName(&nbuf, l, "linear_attn.conv1d.weight"), mc.linear_conv_kernel_dim),
                .a_log = try ctx.uploadExactF32Range(try ctx.layerName(&nbuf, l, "linear_attn.A_log"), hv_off, hv_loc),
                .dt_bias = try ctx.decodeVectorToF16Slice(try ctx.layerName(&nbuf, l, "linear_attn.dt_bias"), hv_off, hv_loc),
                .norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "linear_attn.norm.weight")),
            } };
            lw.sub_idx = num_gdn_layers;
            num_gdn_layers += 1;
        } else {
            const qsa_q_rows = 2 * mc.num_attention_heads * mc.head_dim;
            const qsa_kv_rows = mc.num_key_value_heads * mc.head_dim;
            const qsa_o_cols = mc.num_attention_heads * mc.head_dim;
            lw.attn = .{ .qsa = .{
                .q = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.q_proj.weight"), qsa_q_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_q_row_off, .row_count = sh.qsa_q_rows_local } }),
                .k = if (sh.shard_qsa_kv)
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.k_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } })
                else
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.k_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .full),
                .v = if (sh.shard_qsa_kv)
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.v_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } })
                else
                    try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.v_proj.weight"), qsa_kv_rows, mc.hidden_size, true, .full),
                .o = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "self_attn.o_proj.weight"), mc.hidden_size, qsa_o_cols, true, .{ .k_shard = .{ .k_lo = sh.qsa_o_k_lo, .k_slice = sh.qsa_o_k_slice } }),
                .q_norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.q_norm.weight")),
                .k_norm = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.k_norm.weight")),
                .idx_qk = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.index_qk_proj.weight")),
                .idx_q_ln = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.q_layernorm.weight")),
                .idx_k_ln = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "self_attn.indexer.k_layernorm.weight")),
            } };
            lw.sub_idx = num_qsa_layers;
            num_qsa_layers += 1;
        }

        const moe_sh = sh.moeShardForLayer(&mc, l);
        const sh_sh = sh.shShardForLayer(&mc, l);
        const shards = fitq_loader.fitqMoeShardsForLayer(&mc, sh, l);
        const w13_handle = if (offload_moe)
            try ctx.initOffloadedExpertsHandle(l, true, shards.w13, layer_layouts)
        else
            try ctx.uploadExperts(l, true, shards.w13);
        const w2_handle = if (offload_moe)
            try ctx.initOffloadedExpertsHandle(l, false, shards.w2, layer_layouts)
        else
            try ctx.uploadExperts(l, false, shards.w2);

        if (ep_opt) |*ep| {
            const copy_ctx = Fitq2LayerCopyCtx{
                .allocator = allocator,
                .c = &c,
                .names = names,
                .layer_idx = l,
                .w13_shard = shards.w13,
                .w2_shard = shards.w2,
            };
            try ep.stageLayerFitq(l, .{
                .experts = layer_layouts,
                .copy_ctx = &copy_ctx,
                .copy_fn = Fitq2LayerCopyCtx.copy,
            });
            ep.attachLayerDescTables(
                l,
                weights_arena.buf,
                w13_handle.descs.offset,
                weights_arena.buf,
                w2_handle.descs.offset,
            );
        }

        lw.moe = .{
            .gate = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.gate.weight")),
            .sh_gate_w = try ctx.uploadExactOrConvertedF16(try ctx.layerName(&nbuf, l, "mlp.shared_expert_gate.weight")),
            .w13 = w13_handle,
            .w2 = w2_handle,
            .sh_gate = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.gate_proj.weight"), mc.shared_expert_intermediate_size, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } }),
            .sh_up = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.up_proj.weight"), mc.shared_expert_intermediate_size, mc.hidden_size, true, .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } }),
            .sh_down = try ctx.uploadMatrix(try ctx.layerName(&nbuf, l, "mlp.shared_expert.down_proj.weight"), mc.hidden_size, mc.shared_expert_intermediate_size, true, .{ .k_shard = .{ .k_lo = sh_sh.off, .k_slice = sh_sh.len } }),
            .inter_local = moe_sh.len,
            .w13_part_off = moe_sh.off,
            .sh_inter_local = sh_sh.len,
        };

        layers[l] = lw;
        loaded_layers = l + 1;
        layer_committed = true;
    }

    const tot_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_total0));
    const open_ns: u64 = @intCast(@max(@as(i128, 0), util.nowNs() - t_open0));
    return .{
        .allocator = allocator,
        .device = device,
        .dev_idx = dev_idx,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .sh = sh,
        .mc = mc,
        .stream = null,
        .mapped_pack = null,
        .owned_mmap = null,
        .q_copy = q_copy,
        .expert_pager = ep_opt,
        .profile = .{
            .open_mmap_ns = open_ns,
            .upload_ns = ctx.upload_ns,
            .rank_total_ns = tot_ns,
        },
        .ple_storage = .ram,
        .ple_total_bytes = ple_total_bytes,
        .weights_arena = weights_arena,
        .is_real_weights = num_layers >= 40,
        .has_vision = false,
        .host_embed = cfg.host_embed,
        .host_embed_buf = ctx.host_embed_buf,
        .mtp = null,
        .embed_row_i8 = emb.i8_sl,
        .embed_row_scale = emb.sc_sl,
        .final_hc_norm = final_hc_norm,
        .final_hc_down = final_hc_down,
        .final_hc_up = final_hc_up,
        .lm_head = lm_head,
        .layers = layers,
        .num_ple_layers = num_ple_layers,
        .num_gdn_layers = num_gdn_layers,
        .num_qsa_layers = num_qsa_layers,
    };
}

// ---------------------------------------------------------------------------
// Synthetic FITQ 2.0 Qwen4 unit tests (CPU-only mock HAL)
// ---------------------------------------------------------------------------

fn synthXs32(state: *u32) u32 {
    var x = state.*;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    state.* = x;
    return x;
}

fn writeCanonicalManifestAndShard(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
) !void {
    const H: usize = 128;
    const HC: usize = 4;
    const R_hc: usize = 64;
    const HCH: usize = HC * H;
    const K_EXP: usize = 256;
    const n_exp: usize = 4;

    const RecSpec = struct {
        name: []const u8,
        kind: enum { exact_f16, exact_f32, plain8, pk, signs },
        layer: i32,
        role: []const u8,
        shape: [2]usize,
        rank: u8,
        code: fitq2.Code = .fq4,
        rot_in: usize = 1,
        rot_out: usize = 1,
        sign_in: ?[]const u8 = null,
        unit: f32 = 0.0625,
        block: usize = 0,
        seed: u32 = 1,
    };

    const specs = [_]RecSpec{
        .{ .name = "model.language_model.embed_tokens.weight", .kind = .plain8, .layer = -1, .role = "embedding", .shape = .{ 128, H }, .rank = 2, .seed = 10 },
        .{ .name = "model.language_model.hyper_connection_mixer.hc_norm.weight", .kind = .exact_f16, .layer = -1, .role = "mixer_final", .shape = .{ H, 1 }, .rank = 1, .seed = 11 },
        .{ .name = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", .kind = .exact_f16, .layer = -1, .role = "mixer_final", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 12 },
        .{ .name = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", .kind = .exact_f16, .layer = -1, .role = "mixer_final", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 13 },
        .{ .name = "lm_head.weight", .kind = .pk, .layer = -1, .role = "head", .shape = .{ 128, H }, .rank = 2, .code = .fq5, .rot_in = H, .sign_in = "signs.h", .unit = 0.03125, .seed = 14 },

        // Signs
        .{ .name = "signs.h", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ H, 1 }, .rank = 1, .block = H, .seed = 20 },
        .{ .name = "signs.o", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ K_EXP, 1 }, .rank = 1, .block = 128, .seed = 21 },
        .{ .name = "signs.v", .kind = .signs, .layer = -1, .role = "signs", .shape = .{ 512, 1 }, .rank = 1, .block = 256, .seed = 22 },

        // Layer 0 (GDN)
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ H, 1 }, .rank = 1, .seed = 30 },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 31 },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 32 },
        .{ .name = "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", .kind = .exact_f16, .layer = 0, .role = "mixer_inject", .shape = .{ HC, 1 }, .rank = 1, .seed = 33 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ H, 1 }, .rank = 1, .seed = 34 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ R_hc, HCH }, .rank = 2, .seed = 35 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", .kind = .exact_f16, .layer = 0, .role = "mixer", .shape = .{ HCH, R_hc }, .rank = 2, .seed = 36 },
        .{ .name = "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight", .kind = .exact_f16, .layer = 0, .role = "mixer_inject", .shape = .{ HC, 1 }, .rank = 1, .seed = 37 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", .kind = .pk, .layer = 0, .role = "linear_attn", .shape = .{ 1024, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 40 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight", .kind = .pk, .layer = 0, .role = "linear_attn", .shape = .{ 512, H }, .rank = 2, .code = .fq3, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 41 },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.weight", .kind = .pk, .layer = 0, .role = "linear_attn", .shape = .{ H, 512 }, .rank = 2, .code = .fq4, .rot_in = 256, .sign_in = "signs.v", .unit = 0.0625, .seed = 42 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_a.weight", .kind = .exact_f16, .layer = 0, .role = "linear_gate", .shape = .{ 4, H }, .rank = 2, .seed = 43 },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b.weight", .kind = .exact_f16, .layer = 0, .role = "linear_gate", .shape = .{ 4, H }, .rank = 2, .seed = 44 },
        .{ .name = "model.language_model.layers.0.linear_attn.conv1d.weight", .kind = .exact_f16, .layer = 0, .role = "exact_misc", .shape = .{ 1024, 4 }, .rank = 2, .seed = 45 },
        .{ .name = "model.language_model.layers.0.linear_attn.A_log", .kind = .exact_f32, .layer = 0, .role = "exact_misc", .shape = .{ 4, 1 }, .rank = 1, .seed = 46 },
        .{ .name = "model.language_model.layers.0.linear_attn.dt_bias", .kind = .exact_f16, .layer = 0, .role = "exact_misc", .shape = .{ 4, 1 }, .rank = 1, .seed = 47 },
        .{ .name = "model.language_model.layers.0.linear_attn.norm.weight", .kind = .exact_f16, .layer = 0, .role = "norms", .shape = .{ 128, 1 }, .rank = 1, .seed = 48 },
        .{ .name = "model.language_model.layers.0.mlp.gate.weight", .kind = .exact_f16, .layer = 0, .role = "router", .shape = .{ n_exp, H }, .rank = 2, .seed = 49 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert_gate.weight", .kind = .exact_f16, .layer = 0, .role = "router", .shape = .{ 1, H }, .rank = 2, .seed = 50 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", .kind = .pk, .layer = 0, .role = "shared", .shape = .{ K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 51 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", .kind = .pk, .layer = 0, .role = "shared", .shape = .{ K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 52 },
        .{ .name = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", .kind = .pk, .layer = 0, .role = "shared", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq2, .rot_in = 128, .sign_in = "signs.o", .unit = 0.125, .seed = 53 },

        // Experts (mixed codes across experts to test fitq_code_mask u32)
        .{ .name = "model.language_model.layers.0.mlp.experts.0.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq4, .rot_in = H, .rot_out = 64, .sign_in = "signs.h", .unit = 0.0625, .seed = 60 },
        .{ .name = "model.language_model.layers.0.mlp.experts.0.down", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq5, .rot_in = 128, .sign_in = "signs.o", .unit = 0.03125, .seed = 61 },
        .{ .name = "model.language_model.layers.0.mlp.experts.1.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq2p5, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 62 },
        .{ .name = "model.language_model.layers.0.mlp.experts.1.down", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq4, .rot_in = 128, .sign_in = "signs.o", .unit = 0.0625, .seed = 63 },
        .{ .name = "model.language_model.layers.0.mlp.experts.2.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq6, .rot_in = H, .sign_in = "signs.h", .unit = 0.015625, .seed = 64 },
        .{ .name = "model.language_model.layers.0.mlp.experts.2.down", .kind = .plain8, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .rot_in = 128, .sign_in = "signs.o", .seed = 65 },
        .{ .name = "model.language_model.layers.0.mlp.experts.3.gate_up", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ 2 * K_EXP, H }, .rank = 2, .code = .fq3p5, .rot_in = H, .sign_in = "signs.h", .unit = 0.0625, .seed = 66 },
        .{ .name = "model.language_model.layers.0.mlp.experts.3.down", .kind = .pk, .layer = 0, .role = "experts", .shape = .{ H, K_EXP }, .rank = 2, .code = .fq1p5, .rot_in = 128, .sign_in = "signs.o", .unit = 0.125, .seed = 67 },
    };

    // Sort indices by record name strictly ascending (required by FITQ 2.0).
    var order: [specs.len]usize = undefined;
    for (0..specs.len) |i| order[i] = i;
    std.sort.pdq(usize, &order, &specs, struct {
        fn lt(sp: *const [specs.len]RecSpec, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, sp[a].name, sp[b].name);
        }
    }.lt);

    const BlobPart = struct { st_name: []u8, dtype_str: []const u8, shape: [3]usize, rank: u8, data: []u8 };
    var parts_list: std.ArrayList(BlobPart) = .empty;
    defer {
        for (parts_list.items) |p| {
            allocator.free(p.st_name);
            allocator.free(p.data);
        }
        parts_list.deinit(allocator);
    }

    const RecBuild = struct {
        rec_json: []u8,
        sha_hex: [64]u8,
        name: []const u8,
    };
    var rec_builds: std.ArrayList(RecBuild) = .empty;
    defer {
        for (rec_builds.items) |rb| allocator.free(rb.rec_json);
        rec_builds.deinit(allocator);
    }

    for (order) |si| {
        const sp = specs[si];
        var rng = sp.seed | 1;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});

        // Build part payloads in exact manifest parts order (lexicographical).
        var rj: std.Io.Writer.Allocating = .init(allocator);
        errdefer rj.deinit();
        const rw = &rj.writer;
        switch (sp.kind) {
            .exact_f16 => {
                const elems: usize = if (sp.rank == 1) sp.shape[0] else sp.shape[0] * sp.shape[1];
                const buf = try allocator.alloc(u8, elems * 2);
                for (0..elems) |ei| {
                    const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(synthXs32(&rng) % 7)) - 3)) * 0.25 + 1.0;
                    std.mem.writeInt(u16, buf[ei * 2 ..][0..2], @bitCast(@as(f16, @floatCast(val))), .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::data", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "F16", .shape = .{ sp.shape[0], sp.shape[1], 0 }, .rank = sp.rank, .data = buf });
                try rw.print("{{\"dtype\":\"F16\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":", .{ sp.layer, stn, sp.role });
                if (sp.rank == 1) try rw.print("[{d}]", .{sp.shape[0]}) else try rw.print("[{d},{d}]", .{ sp.shape[0], sp.shape[1] });
                try rw.writeAll(",\"shard\":0}");
            },
            .exact_f32 => {
                const elems: usize = sp.shape[0];
                const buf = try allocator.alloc(u8, elems * 4);
                for (0..elems) |ei| {
                    const val: f32 = 0.5 + @as(f32, @floatFromInt(ei)) * 0.1;
                    std.mem.writeInt(u32, buf[ei * 4 ..][0..4], @bitCast(val), .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::data", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "F32", .shape = .{ sp.shape[0], 0, 0 }, .rank = 1, .data = buf });
                try rw.print("{{\"dtype\":\"F32\",\"kind\":\"exact\",\"layer\":{d},\"parts\":{{\"data\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d}],\"shard\":0}}", .{ sp.layer, stn, sp.role, sp.shape[0] });
            },
            .signs => {
                const nw = (sp.shape[0] + 31) / 32;
                const buf = try allocator.alloc(u8, nw * 4);
                for (0..nw) |wi| {
                    var w = synthXs32(&rng);
                    if (wi + 1 == nw and (sp.shape[0] % 32) != 0) {
                        w &= (@as(u32, 1) << @intCast(sp.shape[0] % 32)) - 1;
                    }
                    std.mem.writeInt(u32, buf[wi * 4 ..][0..4], w, .little);
                }
                hasher.update(buf);
                const stn = try std.fmt.allocPrint(allocator, "{s}::bits", .{sp.name});
                try parts_list.append(allocator, .{ .st_name = stn, .dtype_str = "U32", .shape = .{ nw, 0, 0 }, .rank = 1, .data = buf });
                try rw.print("{{\"block\":{d},\"kind\":\"signs\",\"layer\":{d},\"n\":{d},\"parts\":{{\"bits\":\"{s}\"}},\"role\":\"{s}\",\"shape\":[{d}],\"shard\":0}}", .{ if (sp.block > 0) sp.block else sp.shape[0], sp.layer, sp.shape[0], stn, sp.role, sp.shape[0] });
            },
            .plain8 => {
                const n = sp.shape[0];
                const k = sp.shape[1];
                const os_len: usize = if (sp.rot_out > 1) ((n + 31) / 32) * 4 else 0;
                var os_buf: []u8 = &.{};
                if (os_len > 0) {
                    os_buf = try allocator.alloc(u8, os_len);
                    @memset(os_buf, 0x55);
                    hasher.update(os_buf);
                }
                const sr_buf = try allocator.alloc(u8, n * 4);
                for (0..n) |r| {
                    const sc: f32 = 0.02 + @as(f32, @floatFromInt(r % 5)) * 0.005;
                    std.mem.writeInt(u32, sr_buf[r * 4 ..][0..4], @bitCast(sc), .little);
                }
                hasher.update(sr_buf);
                const u8_buf = try allocator.alloc(u8, n * k);
                for (0..n * k) |idx| u8_buf[idx] = @truncate(synthXs32(&rng));
                hasher.update(u8_buf);

                const stn_sr = try std.fmt.allocPrint(allocator, "{s}::s_row", .{sp.name});
                const stn_u8 = try std.fmt.allocPrint(allocator, "{s}::u8", .{sp.name});
                if (os_len > 0) {
                    const stn_os = try std.fmt.allocPrint(allocator, "{s}::out_signs", .{sp.name});
                    try parts_list.append(allocator, .{ .st_name = stn_os, .dtype_str = "U32", .shape = .{ (n + 31) / 32, 0, 0 }, .rank = 1, .data = os_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_u8, .dtype_str = "U8", .shape = .{ n, k, 0 }, .rank = 2, .data = u8_buf });
                    try rw.print("{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.layer, stn_os, stn_sr, stn_u8, sp.role, sp.rot_in, sp.rot_out, n, k });
                } else {
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_u8, .dtype_str = "U8", .shape = .{ n, k, 0 }, .rank = 2, .data = u8_buf });
                    try rw.print("{{\"kind\":\"plain8\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"u8\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.layer, stn_sr, stn_u8, sp.role, sp.rot_in, sp.rot_out, n, k });
                }
                if (sp.sign_in) |sn| try rw.print(",\"sign_in\":\"{s}\"", .{sn});
                try rw.writeAll("}");
            },
            .pk => {
                const n = sp.shape[0];
                const k = sp.shape[1];
                const W: usize = sp.code.spec().W;
                const os_len: usize = if (sp.rot_out > 1) ((n + 31) / 32) * 4 else 0;
                var os_buf: []u8 = &.{};
                if (os_len > 0) {
                    os_buf = try allocator.alloc(u8, os_len);
                    for (0..os_len / 4) |wi| {
                        std.mem.writeInt(u32, os_buf[wi * 4 ..][0..4], synthXs32(&rng), .little);
                    }
                    hasher.update(os_buf);
                }
                const sr_buf = try allocator.alloc(u8, n * 4);
                for (0..n) |r| {
                    const sc: f32 = 0.04 + @as(f32, @floatFromInt(r % 7)) * 0.01;
                    std.mem.writeInt(u32, sr_buf[r * 4 ..][0..4], @bitCast(sc), .little);
                }
                hasher.update(sr_buf);
                const st_len = (k / 16) * (n / 16) * W * 4;
                const st_buf = try allocator.alloc(u8, st_len);
                for (0..st_len / 4) |wi| {
                    std.mem.writeInt(u32, st_buf[wi * 4 ..][0..4], synthXs32(&rng), .little);
                }
                hasher.update(st_buf);

                const stn_sr = try std.fmt.allocPrint(allocator, "{s}::s_row", .{sp.name});
                const stn_st = try std.fmt.allocPrint(allocator, "{s}::streams", .{sp.name});
                if (os_len > 0) {
                    const stn_os = try std.fmt.allocPrint(allocator, "{s}::out_signs", .{sp.name});
                    try parts_list.append(allocator, .{ .st_name = stn_os, .dtype_str = "U32", .shape = .{ (n + 31) / 32, 0, 0 }, .rank = 1, .data = os_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_st, .dtype_str = "U32", .shape = .{ k / 16, n / 16, W }, .rank = 3, .data = st_buf });
                    try rw.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"out_signs\":\"{s}\",\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.code.name(), sp.layer, stn_os, stn_sr, stn_st, sp.role, sp.rot_in, sp.rot_out, n, k });
                } else {
                    try parts_list.append(allocator, .{ .st_name = stn_sr, .dtype_str = "F32", .shape = .{ n, 0, 0 }, .rank = 1, .data = sr_buf });
                    try parts_list.append(allocator, .{ .st_name = stn_st, .dtype_str = "U32", .shape = .{ k / 16, n / 16, W }, .rank = 3, .data = st_buf });
                    try rw.print("{{\"code\":\"{s}\",\"kind\":\"packed\",\"layer\":{d},\"parts\":{{\"s_row\":\"{s}\",\"streams\":\"{s}\"}},\"role\":\"{s}\",\"rot_in\":{d},\"rot_out\":{d},\"shape\":[{d},{d}],\"shard\":0", .{ sp.code.name(), sp.layer, stn_sr, stn_st, sp.role, sp.rot_in, sp.rot_out, n, k });
                }
                if (sp.sign_in) |sn| try rw.print(",\"sign_in\":\"{s}\"", .{sn});
                try rw.print(",\"unit\":{d}}}", .{sp.unit});
            },
        }
        const dig = hasher.finalResult();
        try rec_builds.append(allocator, .{
            .rec_json = try rj.toOwnedSlice(),
            .sha_hex = std.fmt.bytesToHex(dig, .lower),
            .name = sp.name,
        });
    }

    // Write safetensors shard 0.
    var st_hdr: std.Io.Writer.Allocating = .init(allocator);
    defer st_hdr.deinit();
    try st_hdr.writer.writeByte('{');
    var off: u64 = 0;
    for (parts_list.items, 0..) |p, pi| {
        if (pi > 0) try st_hdr.writer.writeByte(',');
        const w = &st_hdr.writer;
        try w.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":", .{ p.st_name, p.dtype_str });
        if (p.rank == 1)
            try w.print("[{d}]", .{p.shape[0]})
        else if (p.rank == 2)
            try w.print("[{d},{d}]", .{ p.shape[0], p.shape[1] })
        else
            try w.print("[{d},{d},{d}]", .{ p.shape[0], p.shape[1], p.shape[2] });
        try w.print(",\"data_offsets\":[{d},{d}]}}", .{ off, off + p.data.len });
        off += p.data.len;
    }
    try st_hdr.writer.writeByte('}');
    while ((st_hdr.written().len % 8) != 0) try st_hdr.writer.writeByte(' ');

    const shard_name = "model-00001-of-00001.safetensors";
    const shard_path = try std.fs.path.join(allocator, &.{ dir, shard_name });
    defer allocator.free(shard_path);
    const sf = try std.Io.Dir.cwd().createFile(io, shard_path, .{});
    defer sf.close(io);
    var sh_hash = std.crypto.hash.sha2.Sha256.init(.{});
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, st_hdr.written().len, .little);
    try sf.writeStreamingAll(io, &len_le);
    sh_hash.update(&len_le);
    try sf.writeStreamingAll(io, st_hdr.written());
    sh_hash.update(st_hdr.written());
    for (parts_list.items) |p| {
        if (p.data.len > 0) {
            try sf.writeStreamingAll(io, p.data);
            sh_hash.update(p.data);
        }
    }
    const shard_bytes = 8 + st_hdr.written().len + off;
    const shard_doff = 8 + st_hdr.written().len;
    const shard_sha = std.fmt.bytesToHex(sh_hash.finalResult(), .lower);

    // Build tensor_sha256 & tensors strings and compute weights_sha256.
    var ts_buf: std.Io.Writer.Allocating = .init(allocator);
    defer ts_buf.deinit();
    try ts_buf.writer.writeByte('{');
    var t_buf: std.Io.Writer.Allocating = .init(allocator);
    defer t_buf.deinit();
    try t_buf.writer.writeByte('{');
    for (rec_builds.items, 0..) |rb, ri| {
        if (ri > 0) {
            try ts_buf.writer.writeByte(',');
            try t_buf.writer.writeByte(',');
        }
        try ts_buf.writer.print("\"{s}\":\"{s}\"", .{ rb.name, rb.sha_hex });
        try t_buf.writer.print("\"{s}\":{s}", .{ rb.name, rb.rec_json });
    }
    try ts_buf.writer.writeByte('}');
    try t_buf.writer.writeByte('}');

    const w_placeholder = "0000000000000000000000000000000000000000000000000000000000000000";
    // Canonical top-level keys: format, meta, tensors, tile_order, version.
    // Canonical meta keys: names, shards, signature, snapshot, tensor_sha256, weights_sha256.
    const names_json = "{\"embedding\":\"model.language_model.embed_tokens.weight\",\"experts\":\"mlp.experts\",\"head\":\"lm_head.weight\",\"layers\":\"model.language_model.layers.\"}";
    var man_aw: std.Io.Writer.Allocating = .init(allocator);
    defer man_aw.deinit();
    try man_aw.writer.print(
        "{{\"format\":\"FITQ\",\"meta\":{{\"names\":{s},\"shards\":[{{\"bytes\":{d},\"data_offset\":{d},\"file\":\"{s}\",\"group\":\"model\",\"sha256\":\"{s}\"}}],\"signature\":\"{s}\",\"snapshot\":\"2.0\",\"tensor_sha256\":{s},\"weights_sha256\":\"{s}\"}},\"tensors\":{s},\"tile_order\":\"input_major\",\"version\":2}}",
        .{ names_json, shard_bytes, shard_doff, shard_name, shard_sha, w_placeholder, ts_buf.written(), w_placeholder, t_buf.written() },
    );
    const man_bytes = man_aw.written();

    // Patch real weights_sha256 matching fitq2.weightsSha256 canonical JSON rules.
    const w_idx = std.mem.indexOf(u8, man_bytes, "\"weights_sha256\":\"").? + "\"weights_sha256\":\"".len;
    const w_hex_real = blk_wh: {
        const ts_slice = ts_buf.written();
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, t_buf.written(), .{});
        defer parsed.deinit();
        var wh = std.crypto.hash.sha2.Sha256.init(.{});
        wh.update("{\"tensor_sha256\":");
        wh.update(ts_slice);
        wh.update(",\"tensors\":{");
        for (rec_builds.items, 0..) |rb, ri| {
            if (ri > 0) wh.update(",");
            const key_hdr = try std.fmt.allocPrint(allocator, "\"{s}\":{{", .{rb.name});
            defer allocator.free(key_hdr);
            wh.update(key_hdr);
            const obj = parsed.value.object.get(rb.name).?.object;
            var obj_keys: std.ArrayList([]const u8) = .empty;
            defer obj_keys.deinit(allocator);
            var it = obj.iterator();
            while (it.next()) |e| {
                if (std.mem.eql(u8, e.key_ptr.*, "parts") or std.mem.eql(u8, e.key_ptr.*, "shard")) continue;
                try obj_keys.append(allocator, e.key_ptr.*);
            }
            std.sort.pdq([]const u8, obj_keys.items, {}, struct {
                fn lt(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
            for (obj_keys.items, 0..) |k, ki| {
                if (ki > 0) wh.update(",");
                const v = obj.get(k).?;
                if (std.mem.eql(u8, k, "unit")) {
                    const fv: f64 = switch (v) {
                        .float => v.float,
                        .integer => @floatFromInt(v.integer),
                        else => unreachable,
                    };
                    var ub: [17]u8 = undefined;
                    wh.update(std.fmt.bufPrint(&ub, "\"unit\":\"{x:0>8}\"", .{@as(u32, @bitCast(@as(f32, @floatCast(fv))))}) catch unreachable);
                } else {
                    const val_json = try std.json.Stringify.valueAlloc(allocator, v, .{ .whitespace = .minified });
                    defer allocator.free(val_json);
                    const kv_s = try std.fmt.allocPrint(allocator, "\"{s}\":{s}", .{ k, val_json });
                    defer allocator.free(kv_s);
                    wh.update(kv_s);
                }
            }
            wh.update("}");
        }
        wh.update("}}");
        break :blk_wh std.fmt.bytesToHex(wh.finalResult(), .lower);
    };
    @memcpy(man_bytes[w_idx..][0..64], &w_hex_real);

    // Patch signature with SHA-256 of canonical manifest holding 64 zeros.
    const sig_idx = std.mem.indexOf(u8, man_bytes, "\"signature\":\"").? + "\"signature\":\"".len;
    var sh = std.crypto.hash.sha2.Sha256.init(.{});
    sh.update(man_bytes);
    const sig_hex = std.fmt.bytesToHex(sh.finalResult(), .lower);
    @memcpy(man_bytes[sig_idx..][0..64], &sig_hex);

    const cfg_json =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "text_config": {
        \\    "hidden_size": 128,
        \\    "intermediate_size": 256,
        \\    "moe_intermediate_size": 256,
        \\    "shared_expert_intermediate_size": 256,
        \\    "num_hidden_layers": 1,
        \\    "num_attention_heads": 4,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 2,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_value_heads": 4,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 2,
        \\    "vocab_size": 128,
        \\    "num_experts": 4,
        \\    "num_experts_per_tok": 2,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 64,
        \\    "full_attention_interval": 4
        \\  },
        \\  "quantization_config": {
        \\    "quant_method": "fitq",
        \\    "manifest": "fitq_manifest.json",
        \\    "tile_order": "input_major"
        \\  }
        \\}
    ;
    const cfg_path = try std.fs.path.join(allocator, &.{ dir, "config.json" });
    defer allocator.free(cfg_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = cfg_json });

    const man_path = try std.fs.path.join(allocator, &.{ dir, fitq2.manifest_filename });
    defer allocator.free(man_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = man_path, .data = man_bytes });
}

test "fitq2_loader VRAM info, TP sharding, input_major k_shard, and MoeExpertPager offload" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const tmp_dir = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(tmp_dir);
    try writeCanonicalManifestAndShard(allocator, io, tmp_dir);
    try std.testing.expect(isFitq2Path(io, tmp_dir));

    const vinfo = try readFitq2VramInfo(allocator, tmp_dir, 1);
    try std.testing.expectEqual(@as(u32, 2), vinfo.mc.quant_version);
    try std.testing.expectEqual(model_config.QuantFormat.fitq, vinfo.mc.quant_format);
    try std.testing.expect(vinfo.full_weights_bytes > 0);
    try std.testing.expect(vinfo.min_moe_pool_bytes > 0);

    const pb_l0 = (try readFitq2PageBytesPerLayer(allocator, tmp_dir, &vinfo.mc, 1, 0)).?;
    defer allocator.free(pb_l0);
    try std.testing.expectEqual(@as(usize, 1), pb_l0.len);

    const cold_ram = (try computeFitq2ColdRamNoSpillBytes(allocator, tmp_dir, &vinfo.mc, 1, 64, 1, false)).?;
    try std.testing.expect(cold_ram > 0);

    const est = try estimateServingVramFromFitq2Tp(allocator, tmp_dir, 2048, 256, 32, .fp16, 1);
    try std.testing.expect(est.weights_bytes > 0);
    try std.testing.expect(est.scratch_bytes > 0);

    const MockHal = struct {
        allocs: std.ArrayList([]align(4096) u8) = .empty,
        sig_vals: [16]u64 align(64) = @splat(1),
        next_sig: usize = 0,
        allocator: std.mem.Allocator,

        fn deinit(self: *@This()) void {
            for (self.allocs.items) |buf| self.allocator.free(buf);
            self.allocs.deinit(self.allocator);
        }
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx_p: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const buf = self.allocator.alignedAlloc(u8, .fromByteUnits(4096), @max(bytes, 4096)) catch return error.OutOfMemory;
            @memset(buf, 0);
            self.allocs.append(self.allocator, buf) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = buf.len,
                .handle = self.allocs.items.len,
                .host_ptr = if (kind == .host_pinned or kind == .host_gpu_cached) buf.ptr else null,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
            return buf.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return .{ .dev_idx = dev, .idx = 1 };
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, sig: ?*hal.Signal) hal.Error!void {
            if (sig) |s| s.host_ptr.?.* = 0;
        }
        fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, off: usize, src: []const u8) hal.Error!void {
            const dst: [*]u8 = @ptrFromInt(buf.va);
            @memcpy(dst[off .. off + src.len], src);
        }
        fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, off: usize) hal.Error!void {
            const src: [*]const u8 = @ptrFromInt(buf.va);
            @memcpy(dst, src[off .. off + dst.len]);
        }
        fn allocSignal(ctx_p: *anyopaque, _: u32) hal.Error!hal.Signal {
            const self: *@This() = @ptrCast(@alignCast(ctx_p));
            const idx = self.next_sig % self.sig_vals.len;
            self.next_sig += 1;
            self.sig_vals[idx] = 1;
            return .{
                .handle_va = @intFromPtr(&self.sig_vals[idx]) - 8,
                .host_ptr = @ptrCast(&self.sig_vals[idx]),
            };
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 144;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}
        fn sdmaSupported(_: *anyopaque, _: u32, _: hal.SdmaLane) bool {
            return false;
        }

        fn halInterface(self: *@This()) hal.DeviceHAL {
            return .{
                .ctx = self,
                .vtable = &.{
                    .initDevices = initDevices,
                    .deinit = deinitFn,
                    .allocMem = allocMem,
                    .importDmabuf = importDmabuf,
                    .freeMem = freeMem,
                    .enablePeerAccess = enablePeer,
                    .loadHsaco = loadHsaco,
                    .getKernel = getKernel,
                    .createQueue = createQueue,
                    .destroyQueue = destroyQueue,
                    .submitKernel = submitKernel,
                    .submitKernelEx = submitKernelEx,
                    .flushQueue = flushQueue,
                    .submitBarrier = submitBarrier,
                    .waitSignal = waitSignal,
                    .pollSignal = pollSignal,
                    .submitCopyAsync = submitCopyAsync,
                    .submitCopyBatchAsync = submitCopyBatchAsync,
                    .copyH2D = copyH2D,
                    .copyD2H = copyD2H,
                    .allocSignal = allocSignal,
                    .freeSignal = freeSignal,
                    .simdCount = simdCount,
                    .gfxTarget = gfxTarget,
                    .beginGraphCapture = beginGraph,
                    .endGraphCapture = endGraph,
                    .replayGraph = replayGraph,
                    .sdmaSupported = sdmaSupported,
                },
            };
        }
    };

    // 1. Offloaded TP=1 load verifying mixed code mask (u32), unit pad[0], and V2 flags.
    {
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        var qw = try initFromFitq2ShardedEx(allocator, mock.halInterface(), 0, .device_cached, tmp_dir, .{
            .moe_offload_vram_slots_per_layer = 2,
            .moe_offload_ram_slots_per_layer = 2,
        }, 1, 0);
        defer qw.deinit();

        try std.testing.expect(qw.expert_pager != null);
        try std.testing.expect(qw.layers[0].moe.w13.isFitq2());
        try std.testing.expect((qw.layers[0].moe.w13.fitq_desc0.flags & abi.HIX2_FITQ_FLAG_V2) != 0);
        try std.testing.expect((qw.layers[0].moe.w13.fitq_desc0.flags & abi.HIX2_FITQ_FLAG_INPUT_MAJOR) != 0);
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.0625))), qw.layers[0].moe.w13.fitq_desc0.pad[0]);
        // Experts 0..3 w13 use fq4, fq2p5, fq6, fq3p5 -> 4 distinct bits in u32 fitq_code_mask.
        const expect_w13_mask: u32 =
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ2P5) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ6) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ3P5);
        try std.testing.expectEqual(expect_w13_mask, qw.layers[0].moe.w13.fitq_code_mask);
        const expect_w2_mask: u32 =
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ5) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ4) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_V2_PLAIN8) |
            (@as(u32, 1) << abi.HIX2_FITQ_CODE_FQ1P5);
        try std.testing.expectEqual(expect_w2_mask, qw.layers[0].moe.w2.fitq_code_mask);
    }

    // 2. Resident TP=2 load verifying input_major k_shard & split_half_row_shard slicing.
    {
        var mock = MockHal{ .allocator = allocator };
        defer mock.deinit();
        var qw = try initFromFitq2ShardedEx(allocator, mock.halInterface(), 0, .device_cached, tmp_dir, .{}, 2, 1);
        defer qw.deinit();
        try std.testing.expect(qw.layers[0].moe.w13.isFitq2());
        try std.testing.expect(qw.layers[0].moe.sh_down.isFitq2());
        try std.testing.expectEqual(@as(u32, 128), qw.layers[0].moe.sh_down.fitq_desc0.k_cols);
    }
}
