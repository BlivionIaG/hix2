//! Unified GGML Quantized Format Decoders, K-first R_GROUP=64 Repackers, GGMLBLB1 Container & CPU Oracles.
//! Supports IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, Q2_K, Q3_K, IQ2_XXS, IQ2_XS, IQ2_S,
//! IQ3_XXS, IQ3_S, IQ1_S, IQ1_M, and MXFP4 across dense and MoE weights.

const std = @import("std");
const abi = @import("abi");
const codebooks = @import("codebooks");
const gguf = @import("gguf.zig");

pub const ROW_GROUP: u32 = abi.HIX2_GGML_R_GROUP;

pub const IQ4_NL_BLOCK_ELEMS: u32 = 32;
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const IQ4_XS_BLOCK_ELEMS: u32 = 256;
pub const IQ4_XS_BLOCK_BYTES: usize = 136;
pub const Q4_K_BLOCK_ELEMS: u32 = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_ELEMS: u32 = 256;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_ELEMS: u32 = 256;
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q8_0_BLOCK_ELEMS: u32 = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q2_K_BLOCK_ELEMS: u32 = 256;
pub const Q2_K_BLOCK_BYTES: usize = 84;
pub const Q3_K_BLOCK_ELEMS: u32 = 256;
pub const Q3_K_BLOCK_BYTES: usize = 110;
pub const IQ2_XXS_BLOCK_ELEMS: u32 = 256;
pub const IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const IQ2_XS_BLOCK_ELEMS: u32 = 256;
pub const IQ2_XS_BLOCK_BYTES: usize = 74;
pub const IQ2_S_BLOCK_ELEMS: u32 = 256;
pub const IQ2_S_BLOCK_BYTES: usize = 82;
pub const IQ3_XXS_BLOCK_ELEMS: u32 = 256;
pub const IQ3_XXS_BLOCK_BYTES: usize = 98;
pub const IQ3_S_BLOCK_ELEMS: u32 = 256;
pub const IQ3_S_BLOCK_BYTES: usize = 110;
pub const IQ1_S_BLOCK_ELEMS: u32 = 256;
pub const IQ1_S_BLOCK_BYTES: usize = 50;
pub const IQ1_M_BLOCK_ELEMS: u32 = 256;
pub const IQ1_M_BLOCK_BYTES: usize = 56;
pub const MXFP4_BLOCK_ELEMS: u32 = 32;
pub const MXFP4_BLOCK_BYTES: usize = 17;

pub const KVALUES_IQ4NL = codebooks.KVALUES_IQ4NL;
pub const KVALUES_MXFP4 = codebooks.KVALUES_MXFP4;
pub const KMASK_IQ2XS = codebooks.KMASK_IQ2XS;
pub const KSIGNS_IQ2XS = codebooks.KSIGNS_IQ2XS;
pub const IQ2XXS_GRID = codebooks.IQ2XXS_GRID;
pub const IQ2XS_GRID = codebooks.IQ2XS_GRID;
pub const IQ2S_GRID = codebooks.IQ2S_GRID;
pub const IQ3XXS_GRID = codebooks.IQ3XXS_GRID;
pub const IQ3S_GRID = codebooks.IQ3S_GRID;
pub const IQ1S_GRID = codebooks.IQ1S_GRID;
pub const IQ1S_GRID_GPU = codebooks.IQ1S_GRID_GPU;
pub const IQ1S_DELTA = codebooks.IQ1S_DELTA;

pub const CB4_IQ4NL_WORDS = [4]u32{
    abi.HIX2_IQ4_CB0,
    abi.HIX2_IQ4_CB1,
    abi.HIX2_IQ4_CB2,
    abi.HIX2_IQ4_CB3,
};

pub const GGML_BLOB_MAGIC: [8]u8 = "GGMLBLB1".*;

pub const NUM_KINDS: usize = abi.HIX2_GGML_NUM_KINDS;

pub const GgmlKind = enum(u32) {
    iq4_nl = abi.HIX2_GGML_KIND_IQ4_NL,
    iq4_xs = abi.HIX2_GGML_KIND_IQ4_XS,
    q4_k = abi.HIX2_GGML_KIND_Q4_K,
    q5_k = abi.HIX2_GGML_KIND_Q5_K,
    q6_k = abi.HIX2_GGML_KIND_Q6_K,
    q8_0 = abi.HIX2_GGML_KIND_Q8_0,
    q2_k = abi.HIX2_GGML_KIND_Q2_K,
    q3_k = abi.HIX2_GGML_KIND_Q3_K,
    iq2_xxs = abi.HIX2_GGML_KIND_IQ2_XXS,
    iq2_xs = abi.HIX2_GGML_KIND_IQ2_XS,
    iq2_s = abi.HIX2_GGML_KIND_IQ2_S,
    iq3_xxs = abi.HIX2_GGML_KIND_IQ3_XXS,
    iq3_s = abi.HIX2_GGML_KIND_IQ3_S,
    iq1_s = abi.HIX2_GGML_KIND_IQ1_S,
    iq1_m = abi.HIX2_GGML_KIND_IQ1_M,
    mxfp4 = abi.HIX2_GGML_KIND_MXFP4,

    pub fn fromU32(raw: u32) !GgmlKind {
        return switch (raw) {
            abi.HIX2_GGML_KIND_IQ4_NL => .iq4_nl,
            abi.HIX2_GGML_KIND_IQ4_XS => .iq4_xs,
            abi.HIX2_GGML_KIND_Q4_K => .q4_k,
            abi.HIX2_GGML_KIND_Q5_K => .q5_k,
            abi.HIX2_GGML_KIND_Q6_K => .q6_k,
            abi.HIX2_GGML_KIND_Q8_0 => .q8_0,
            abi.HIX2_GGML_KIND_Q2_K => .q2_k,
            abi.HIX2_GGML_KIND_Q3_K => .q3_k,
            abi.HIX2_GGML_KIND_IQ2_XXS => .iq2_xxs,
            abi.HIX2_GGML_KIND_IQ2_XS => .iq2_xs,
            abi.HIX2_GGML_KIND_IQ2_S => .iq2_s,
            abi.HIX2_GGML_KIND_IQ3_XXS => .iq3_xxs,
            abi.HIX2_GGML_KIND_IQ3_S => .iq3_s,
            abi.HIX2_GGML_KIND_IQ1_S => .iq1_s,
            abi.HIX2_GGML_KIND_IQ1_M => .iq1_m,
            abi.HIX2_GGML_KIND_MXFP4 => .mxfp4,
            else => error.UnsupportedGgmlType,
        };
    }

    pub fn fromGgufType(t: gguf.GgmlType) ?GgmlKind {
        return switch (t) {
            .iq4_nl => .iq4_nl,
            .iq4_xs => .iq4_xs,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_0 => .q8_0,
            .q2_k => .q2_k,
            .q3_k => .q3_k,
            .iq2_xxs => .iq2_xxs,
            .iq2_xs => .iq2_xs,
            .iq2_s => .iq2_s,
            .iq3_xxs => .iq3_xxs,
            .iq3_s => .iq3_s,
            .iq1_s => .iq1_s,
            .iq1_m => .iq1_m,
            .mxfp4 => .mxfp4,
            else => null,
        };
    }

    pub fn toGgufType(self: GgmlKind) gguf.GgmlType {
        return switch (self) {
            .iq4_nl => .iq4_nl,
            .iq4_xs => .iq4_xs,
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .q6_k => .q6_k,
            .q8_0 => .q8_0,
            .q2_k => .q2_k,
            .q3_k => .q3_k,
            .iq2_xxs => .iq2_xxs,
            .iq2_xs => .iq2_xs,
            .iq2_s => .iq2_s,
            .iq3_xxs => .iq3_xxs,
            .iq3_s => .iq3_s,
            .iq1_s => .iq1_s,
            .iq1_m => .iq1_m,
            .mxfp4 => .mxfp4,
        };
    }

    pub fn blkElems(self: GgmlKind) u32 {
        return switch (self) {
            .iq4_nl, .q8_0, .mxfp4 => 32,
            .iq4_xs, .q4_k, .q5_k, .q6_k, .q2_k, .q3_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m => 256,
        };
    }

    pub fn rawBlockBytes(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl => IQ4_NL_BLOCK_BYTES,
            .iq4_xs => IQ4_XS_BLOCK_BYTES,
            .q4_k => Q4_K_BLOCK_BYTES,
            .q5_k => Q5_K_BLOCK_BYTES,
            .q6_k => Q6_K_BLOCK_BYTES,
            .q8_0 => Q8_0_BLOCK_BYTES,
            .q2_k => Q2_K_BLOCK_BYTES,
            .q3_k => Q3_K_BLOCK_BYTES,
            .iq2_xxs => IQ2_XXS_BLOCK_BYTES,
            .iq2_xs => IQ2_XS_BLOCK_BYTES,
            .iq2_s => IQ2_S_BLOCK_BYTES,
            .iq3_xxs => IQ3_XXS_BLOCK_BYTES,
            .iq3_s => IQ3_S_BLOCK_BYTES,
            .iq1_s => IQ1_S_BLOCK_BYTES,
            .iq1_m => IQ1_M_BLOCK_BYTES,
            .mxfp4 => MXFP4_BLOCK_BYTES,
        };
    }

    pub fn qsWordsPerBlk(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl, .mxfp4 => 4,
            .q8_0, .iq1_s, .iq1_m => 8,
            .q2_k, .q3_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs => 16,
            .iq3_s => 24,
            .iq4_xs, .q4_k, .q5_k, .q6_k => 32,
        };
    }

    pub fn dWordBytes(self: GgmlKind) usize {
        return switch (self) {
            .q4_k, .q5_k, .q2_k => 4,
            .iq4_nl, .iq4_xs, .q6_k, .q8_0, .q3_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m, .mxfp4 => 2,
        };
    }

    pub fn scalesWordsPerBlk(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl, .q8_0, .iq2_xxs, .iq3_xxs, .iq1_s, .mxfp4 => 0,
            .iq3_s => 1,
            .iq4_xs, .iq2_xs, .iq2_s, .iq1_m => 2,
            .q4_k, .q5_k, .q6_k, .q2_k, .q3_k => 4,
        };
    }

    pub fn auxWordsPerBlk(self: GgmlKind) usize {
        return switch (self) {
            .iq4_nl, .iq4_xs, .q4_k, .q8_0, .q2_k, .iq2_xxs, .iq2_xs, .mxfp4 => 0,
            .iq2_s, .iq3_s => 2,
            .iq1_s, .iq1_m => 4,
            .q5_k, .q3_k, .iq3_xxs => 8,
            .q6_k => 16,
        };
    }

    pub fn rowRawBytes(self: GgmlKind, k_cols: u32) !usize {
        const bk = self.blkElems();
        if (k_cols == 0 or (k_cols % bk) != 0) return error.UnalignedKCols;
        return @as(usize, k_cols / bk) * self.rawBlockBytes();
    }

    pub fn repackedBlockBytes(self: GgmlKind) usize {
        return self.qsWordsPerBlk() * 4 +
            self.dWordBytes() +
            self.scalesWordsPerBlk() * 4 +
            self.auxWordsPerBlk() * 4;
    }

    pub fn repackedRowBytes(self: GgmlKind, k_cols: u32) !usize {
        const bk = self.blkElems();
        if (k_cols == 0 or (k_cols % bk) != 0) return error.UnalignedKCols;
        return @as(usize, k_cols / bk) * self.repackedBlockBytes();
    }

    pub fn name(self: GgmlKind) []const u8 {
        return switch (self) {
            .iq4_nl => "IQ4_NL",
            .iq4_xs => "IQ4_XS",
            .q4_k => "Q4_K",
            .q5_k => "Q5_K",
            .q6_k => "Q6_K",
            .q8_0 => "Q8_0",
            .q2_k => "Q2_K",
            .q3_k => "Q3_K",
            .iq2_xxs => "IQ2_XXS",
            .iq2_xs => "IQ2_XS",
            .iq2_s => "IQ2_S",
            .iq3_xxs => "IQ3_XXS",
            .iq3_s => "IQ3_S",
            .iq1_s => "IQ1_S",
            .iq1_m => "IQ1_M",
            .mxfp4 => "MXFP4",
        };
    }
};

pub const ALL_KINDS = [NUM_KINDS]GgmlKind{
    .iq4_nl,  .iq4_xs, .q4_k,    .q5_k,
    .q6_k,    .q8_0,   .q2_k,    .q3_k,
    .iq2_xxs, .iq2_xs, .iq2_s,   .iq3_xxs,
    .iq3_s,   .iq1_s,  .iq1_m,   .mxfp4,
};

pub const KERNEL_SUFFIXES = [NUM_KINDS][]const u8{
    "iq4_nl",  "iq4_xs", "q4_k",    "q5_k",
    "q6_k",    "q8_0",   "q2_k",    "q3_k",
    "iq2_xxs", "iq2_xs", "iq2_s",   "iq3_xxs",
    "iq3_s",   "iq1_s",  "iq1_m",   "mxfp4",
};

pub fn e8m0ToF32Half(e: u8) f32 {
    const bits: u32 = if (e < 2)
        (@as(u32, 0x00200000) << @intCast(e))
    else
        (@as(u32, e - 1) << 23);
    return @bitCast(bits);
}

pub fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

fn readU16Le(b: []const u8) u16 {
    return std.mem.readInt(u16, b[0..2], .little);
}

fn readU32Le(b: []const u8) u32 {
    return std.mem.readInt(u32, b[0..4], .little);
}

fn writeU16Le(b: []u8, v: u16) void {
    std.mem.writeInt(u16, b[0..2], v, .little);
}

fn writeU32Le(b: []u8, v: u32) void {
    std.mem.writeInt(u32, b[0..4], v, .little);
}

fn getScaleMinK4(j: usize, q: []const u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    }
    return .{
        .sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

fn packScaleMinK4(sc: [8]u8, mn: [8]u8, q: *[12]u8) void {
    @memset(q, 0);
    for (0..4) |j| {
        q[j] = (sc[j] & 63) | (((sc[j + 4] >> 4) & 3) << 6);
        q[j + 4] = (mn[j] & 63) | (((mn[j + 4] >> 4) & 3) << 6);
        q[j + 8] = (sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4);
    }
}

/// Canonical GGML `dequantize_row_iq4_nl`.
pub fn dequantRowIq4Nl(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ4_NL_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ4_NL_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ4_NL_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const blk = raw_row[ib * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs = blk[2..18];
        const dst = out_f32[ib * 32 ..][0..32];
        for (0..16) |j| {
            dst[j] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] & 0x0F]));
            dst[j + 16] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] >> 4]));
        }
    }
}

/// Canonical GGML `dequantize_row_iq4_xs`.
pub fn dequantRowIq4Xs(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ4_XS_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ4_XS_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ4_XS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const scales_h = readU16Le(blk[2..4]);
        const scales_l = blk[4..8];
        const qs_all = blk[8..136];
        for (0..8) |ib| {
            const ls_lo: i32 = @intCast((scales_l[ib / 2] >> @intCast(4 * (ib % 2))) & 0x0F);
            const ls_hi: i32 = @intCast(((scales_h >> @intCast(2 * ib)) & 3) << 4);
            const ls: i32 = (ls_lo | ls_hi) - 32;
            const dl = d * @as(f32, @floatFromInt(ls));
            const qs = qs_all[ib * 16 ..][0..16];
            const dst = out_f32[i * 256 + ib * 32 ..][0..32];
            for (0..16) |j| {
                dst[j] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] & 0x0F]));
                dst[j + 16] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[qs[j] >> 4]));
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q4_K`.
pub fn dequantRowQ4K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q4_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q4_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q4_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q4_K_BLOCK_BYTES ..][0..Q4_K_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const dmin = f16BitsToF32(readU16Le(blk[2..4]));
        const sc = blk[4..16];
        const qs = blk[16..144];
        for (0..4) |c| {
            const q = qs[c * 32 ..][0..32];
            const is = c * 2;
            const sm0 = getScaleMinK4(is + 0, sc);
            const sm1 = getScaleMinK4(is + 1, sc);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const dst = out_f32[i * 256 + c * 64 ..][0..64];
            for (0..32) |l| {
                dst[l] = d1 * @as(f32, @floatFromInt(q[l] & 0xF)) - m1;
                dst[l + 32] = d2 * @as(f32, @floatFromInt(q[l] >> 4)) - m2;
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q5_K`.
pub fn dequantRowQ5K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q5_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q5_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q5_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q5_K_BLOCK_BYTES ..][0..Q5_K_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const dmin = f16BitsToF32(readU16Le(blk[2..4]));
        const sc = blk[4..16];
        const qh = blk[16..48];
        const qs = blk[48..176];
        for (0..4) |c| {
            const q = qs[c * 32 ..][0..32];
            const is = c * 2;
            const m1_bit: u8 = @as(u8, 1) << @intCast(is);
            const m2_bit: u8 = @as(u8, 1) << @intCast(is + 1);
            const sm0 = getScaleMinK4(is + 0, sc);
            const sm1 = getScaleMinK4(is + 1, sc);
            const d1 = d * @as(f32, @floatFromInt(sm0.sc));
            const m1 = dmin * @as(f32, @floatFromInt(sm0.m));
            const d2 = d * @as(f32, @floatFromInt(sm1.sc));
            const m2 = dmin * @as(f32, @floatFromInt(sm1.m));
            const dst = out_f32[i * 256 + c * 64 ..][0..64];
            for (0..32) |l| {
                const hi1: i32 = if ((qh[l] & m1_bit) != 0) 16 else 0;
                const hi2: i32 = if ((qh[l] & m2_bit) != 0) 16 else 0;
                dst[l] = d1 * @as(f32, @floatFromInt(@as(i32, q[l] & 0xF) + hi1)) - m1;
                dst[l + 32] = d2 * @as(f32, @floatFromInt(@as(i32, q[l] >> 4) + hi2)) - m2;
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q6_K`.
pub fn dequantRowQ6K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q6_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q6_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q6_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q6_K_BLOCK_BYTES ..][0..Q6_K_BLOCK_BYTES];
        const ql_all = blk[0..128];
        const qh_all = blk[128..192];
        const sc_all = blk[192..208];
        const d = f16BitsToF32(readU16Le(blk[208..210]));
        for (0..2) |hc| {
            const ql = ql_all[hc * 64 ..][0..64];
            const qh = qh_all[hc * 32 ..][0..32];
            const sc = sc_all[hc * 8 ..][0..8];
            const dst = out_f32[i * 256 + hc * 128 ..][0..128];
            for (0..32) |l| {
                const is = l / 16;
                const q1: i32 = @as(i32, @intCast((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4))) - 32;
                const q2: i32 = @as(i32, @intCast((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4))) - 32;
                const q3: i32 = @as(i32, @intCast((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4))) - 32;
                const q4: i32 = @as(i32, @intCast((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4))) - 32;
                const s0: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 0])));
                const s1: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 2])));
                const s2: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 4])));
                const s3: f32 = @floatFromInt(@as(i8, @bitCast(sc[is + 6])));
                dst[l + 0] = d * s0 * @as(f32, @floatFromInt(q1));
                dst[l + 32] = d * s1 * @as(f32, @floatFromInt(q2));
                dst[l + 64] = d * s2 * @as(f32, @floatFromInt(q3));
                dst[l + 96] = d * s3 * @as(f32, @floatFromInt(q4));
            }
        }
    }
}

/// Canonical GGML `dequantize_row_q8_0`.
pub fn dequantRowQ80(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q8_0_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q8_0_BLOCK_ELEMS;
    if (raw_row.len != nb * Q8_0_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const blk = raw_row[ib * Q8_0_BLOCK_BYTES ..][0..Q8_0_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs = blk[2..34];
        const dst = out_f32[ib * 32 ..][0..32];
        for (0..32) |j| {
            dst[j] = d * @as(f32, @floatFromInt(@as(i8, @bitCast(qs[j]))));
        }
    }
}

/// Canonical GGML `dequantize_row_q2_K`.
pub fn dequantRowQ2K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q2_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q2_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q2_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q2_K_BLOCK_BYTES ..][0..Q2_K_BLOCK_BYTES];
        const scales = blk[0..16];
        const qs_all = blk[16..80];
        const d = f16BitsToF32(readU16Le(blk[80..82]));
        const dmin = f16BitsToF32(readU16Le(blk[82..84]));
        var is: usize = 0;
        var dst_off: usize = i * 256;
        for (0..2) |hc| {
            const q = qs_all[hc * 32 ..][0..32];
            var shift: u3 = 0;
            for (0..4) |_| {
                var sc = scales[is];
                is += 1;
                var dl = d * @as(f32, @floatFromInt(sc & 0xF));
                var ml = dmin * @as(f32, @floatFromInt(sc >> 4));
                for (0..16) |l| {
                    out_f32[dst_off] = dl * @as(f32, @floatFromInt((q[l] >> shift) & 3)) - ml;
                    dst_off += 1;
                }
                sc = scales[is];
                is += 1;
                dl = d * @as(f32, @floatFromInt(sc & 0xF));
                ml = dmin * @as(f32, @floatFromInt(sc >> 4));
                for (0..16) |l| {
                    out_f32[dst_off] = dl * @as(f32, @floatFromInt((q[l + 16] >> shift) & 3)) - ml;
                    dst_off += 1;
                }
                shift +%= 2;
            }
        }
    }
}

fn unpackQ3KScales(sc12: []const u8) [4]u32 {
    const kmask1: u32 = 0x03030303;
    const kmask2: u32 = 0x0f0f0f0f;
    const a0 = readU32Le(sc12[0..4]);
    const a1 = readU32Le(sc12[4..8]);
    const tmp = readU32Le(sc12[8..12]);
    return .{
        (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
        (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
        ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
        ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
    };
}

/// Canonical GGML `dequantize_row_q3_K`.
pub fn dequantRowQ3K(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % Q3_K_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / Q3_K_BLOCK_ELEMS;
    if (raw_row.len != nb * Q3_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * Q3_K_BLOCK_BYTES ..][0..Q3_K_BLOCK_BYTES];
        const hm = blk[0..32];
        const qs_all = blk[32..96];
        const sc_words = unpackQ3KScales(blk[96..108]);
        const d_all = f16BitsToF32(readU16Le(blk[108..110]));
        var is: usize = 0;
        var dst_off: usize = i * 256;
        var m: u8 = 1;
        for (0..2) |hc| {
            const q = qs_all[hc * 32 ..][0..32];
            var shift: u3 = 0;
            for (0..4) |_| {
                const s0_raw: i32 = @as(i32, @as(i8, @bitCast(@as(u8, @intCast((sc_words[is >> 2] >> @intCast((is & 3) * 8)) & 0xFF))))) - 32;
                is += 1;
                const dl0 = d_all * @as(f32, @floatFromInt(s0_raw));
                for (0..16) |l| {
                    const qv: i32 = @as(i32, (q[l] >> shift) & 3) - (if ((hm[l] & m) != 0) @as(i32, 0) else @as(i32, 4));
                    out_f32[dst_off] = dl0 * @as(f32, @floatFromInt(qv));
                    dst_off += 1;
                }
                const s1_raw: i32 = @as(i32, @as(i8, @bitCast(@as(u8, @intCast((sc_words[is >> 2] >> @intCast((is & 3) * 8)) & 0xFF))))) - 32;
                is += 1;
                const dl1 = d_all * @as(f32, @floatFromInt(s1_raw));
                for (0..16) |l| {
                    const qv: i32 = @as(i32, (q[l + 16] >> shift) & 3) - (if ((hm[l + 16] & m) != 0) @as(i32, 0) else @as(i32, 4));
                    out_f32[dst_off] = dl1 * @as(f32, @floatFromInt(qv));
                    dst_off += 1;
                }
                shift +%= 2;
                m <<= 1;
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq2_xxs`.
pub fn dequantRowIq2Xxs(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ2_XXS_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ2_XXS_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ2_XXS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ2_XXS_BLOCK_BYTES ..][0..IQ2_XXS_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        for (0..8) |ib32| {
            const aux0 = readU32Le(blk[2 + ib32 * 8 ..][0..4]);
            const aux1 = readU32Le(blk[2 + ib32 * 8 + 4 ..][0..4]);
            const db = d * (0.5 + @as(f32, @floatFromInt(aux1 >> 28))) * 0.25;
            for (0..4) |l| {
                const g = IQ2XXS_GRID[(aux0 >> @intCast(l * 8)) & 0xFF];
                const signs = KSIGNS_IQ2XS[(aux1 >> @intCast(7 * l)) & 127];
                const dst = out_f32[i * 256 + ib32 * 32 + l * 8 ..][0..8];
                for (0..8) |j| {
                    const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
                    dst[j] = db * gv * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq2_xs`.
pub fn dequantRowIq2Xs(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ2_XS_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ2_XS_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ2_XS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ2_XS_BLOCK_BYTES ..][0..IQ2_XS_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const scales = blk[66..74];
        for (0..8) |ib32| {
            const db = [2]f32{
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0xF))) * 0.25,
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25,
            };
            for (0..4) |l| {
                const q16 = readU16Le(blk[2 + (4 * ib32 + l) * 2 ..][0..2]);
                const g = IQ2XS_GRID[q16 & 511];
                const signs = KSIGNS_IQ2XS[q16 >> 9];
                const dst = out_f32[i * 256 + ib32 * 32 + l * 8 ..][0..8];
                const dl = db[l / 2];
                for (0..8) |j| {
                    const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
                    dst[j] = dl * gv * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq2_s`.
pub fn dequantRowIq2S(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ2_S_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ2_S_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ2_S_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ2_S_BLOCK_BYTES ..][0..IQ2_S_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs_all = blk[2..34];
        const signs_all = blk[34..66];
        const qh = blk[66..74];
        const scales = blk[74..82];
        for (0..8) |ib32| {
            const db = [2]f32{
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0xF))) * 0.25,
                d * (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25,
            };
            const qs = qs_all[ib32 * 4 ..][0..4];
            const signs = signs_all[ib32 * 4 ..][0..4];
            for (0..4) |l| {
                const idx: usize = @as(usize, qs[l]) | (@as(usize, (qh[ib32] >> @intCast(2 * l)) & 3) << 8);
                const g = IQ2S_GRID[idx];
                const dst = out_f32[i * 256 + ib32 * 32 + l * 8 ..][0..8];
                const dl = db[l / 2];
                for (0..8) |j| {
                    const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
                    dst[j] = dl * gv * (if ((signs[l] & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq3_xxs`.
pub fn dequantRowIq3Xxs(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ3_XXS_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ3_XXS_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ3_XXS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ3_XXS_BLOCK_BYTES ..][0..IQ3_XXS_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs_all = blk[2..66];
        const sc_sgn_all = blk[66..98];
        for (0..8) |ib32| {
            const aux32 = readU32Le(sc_sgn_all[ib32 * 4 ..][0..4]);
            const db = d * (0.5 + @as(f32, @floatFromInt(aux32 >> 28))) * 0.5;
            const qs = qs_all[ib32 * 8 ..][0..8];
            for (0..4) |l| {
                const signs = KSIGNS_IQ2XS[(aux32 >> @intCast(7 * l)) & 127];
                const g1 = IQ3XXS_GRID[qs[2 * l + 0]];
                const g2 = IQ3XXS_GRID[qs[2 * l + 1]];
                const dst = out_f32[i * 256 + ib32 * 32 + l * 8 ..][0..8];
                for (0..4) |j| {
                    const v1: f32 = @floatFromInt((g1 >> @intCast(j * 8)) & 0xFF);
                    const v2: f32 = @floatFromInt((g2 >> @intCast(j * 8)) & 0xFF);
                    dst[j + 0] = db * v1 * (if ((signs & KMASK_IQ2XS[j + 0]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                    dst[j + 4] = db * v2 * (if ((signs & KMASK_IQ2XS[j + 4]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq3_s`.
pub fn dequantRowIq3S(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ3_S_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ3_S_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ3_S_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ3_S_BLOCK_BYTES ..][0..IQ3_S_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs_all = blk[2..66];
        const qh_all = blk[66..74];
        const signs_all = blk[74..106];
        const scales = blk[106..110];
        for (0..8) |ib32| {
            const sc_n: u32 = if ((ib32 & 1) == 0) (scales[ib32 / 2] & 0xF) else (scales[ib32 / 2] >> 4);
            const db = d * @as(f32, @floatFromInt(1 + 2 * sc_n));
            const qs = qs_all[ib32 * 8 ..][0..8];
            const qh_b = qh_all[ib32];
            const signs = signs_all[ib32 * 4 ..][0..4];
            for (0..4) |l| {
                const idx1: usize = @as(usize, qs[2 * l + 0]) | (@as(usize, (qh_b >> @intCast(2 * l + 0)) & 1) << 8);
                const idx2: usize = @as(usize, qs[2 * l + 1]) | (@as(usize, (qh_b >> @intCast(2 * l + 1)) & 1) << 8);
                const g1 = IQ3S_GRID[idx1];
                const g2 = IQ3S_GRID[idx2];
                const dst = out_f32[i * 256 + ib32 * 32 + l * 8 ..][0..8];
                for (0..4) |j| {
                    const v1: f32 = @floatFromInt((g1 >> @intCast(j * 8)) & 0xFF);
                    const v2: f32 = @floatFromInt((g2 >> @intCast(j * 8)) & 0xFF);
                    dst[j + 0] = db * v1 * (if ((signs[l] & KMASK_IQ2XS[j + 0]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                    dst[j + 4] = db * v2 * (if ((signs[l] & KMASK_IQ2XS[j + 4]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq1_s`.
pub fn dequantRowIq1S(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ1_S_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ1_S_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ1_S_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ1_S_BLOCK_BYTES ..][0..IQ1_S_BLOCK_BYTES];
        const d = f16BitsToF32(readU16Le(blk[0..2]));
        const qs_all = blk[2..34];
        const qh_all = blk[34..50];
        for (0..8) |ib| {
            const qh_ib = readU16Le(qh_all[ib * 2 ..][0..2]);
            const dl = d * @as(f32, @floatFromInt(2 * ((qh_ib >> 12) & 7) + 1));
            const delta: f32 = if ((qh_ib & 0x8000) != 0) -IQ1S_DELTA else IQ1S_DELTA;
            const qs = qs_all[ib * 4 ..][0..4];
            for (0..4) |l| {
                const idx: usize = @as(usize, qs[l]) | (@as(usize, (qh_ib >> @intCast(3 * l)) & 7) << 8);
                const g = IQ1S_GRID[idx];
                const dst = out_f32[i * 256 + ib * 32 + l * 8 ..][0..8];
                for (0..8) |j| {
                    const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
                    dst[j] = dl * (@as(f32, @floatFromInt(gv)) + delta);
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_iq1_m`.
pub fn dequantRowIq1M(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % IQ1_M_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / IQ1_M_BLOCK_ELEMS;
    if (raw_row.len != nb * IQ1_M_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk = raw_row[i * IQ1_M_BLOCK_BYTES ..][0..IQ1_M_BLOCK_BYTES];
        const qs_all = blk[0..32];
        const qh_all = blk[32..48];
        const sc_all = blk[48..56];
        const sc0 = readU16Le(sc_all[0..2]);
        const sc1 = readU16Le(sc_all[2..4]);
        const sc2 = readU16Le(sc_all[4..6]);
        const sc3 = readU16Le(sc_all[6..8]);
        const d_bits: u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
        const d = f16BitsToF32(d_bits);
        const sc_arr = [4]u16{ sc0, sc1, sc2, sc3 };

        for (0..8) |ib| {
            const sc_u = sc_arr[ib / 2];
            const sh: u4 = @intCast(6 * (ib % 2));
            const dl1 = d * @as(f32, @floatFromInt(2 * ((sc_u >> sh) & 7) + 1));
            const dl2 = d * @as(f32, @floatFromInt(2 * ((sc_u >> (sh + 3)) & 7) + 1));
            const qs = qs_all[ib * 4 ..][0..4];
            const qh = qh_all[ib * 2 ..][0..2];
            const idxs = [4]usize{
                @as(usize, qs[0]) | (@as(usize, qh[0] & 7) << 8),
                @as(usize, qs[1]) | (@as(usize, (qh[0] >> 4) & 7) << 8),
                @as(usize, qs[2]) | (@as(usize, qh[1] & 7) << 8),
                @as(usize, qs[3]) | (@as(usize, (qh[1] >> 4) & 7) << 8),
            };
            const deltas = [4]f32{
                if ((qh[0] & 0x08) != 0) -IQ1S_DELTA else IQ1S_DELTA,
                if ((qh[0] & 0x80) != 0) -IQ1S_DELTA else IQ1S_DELTA,
                if ((qh[1] & 0x08) != 0) -IQ1S_DELTA else IQ1S_DELTA,
                if ((qh[1] & 0x80) != 0) -IQ1S_DELTA else IQ1S_DELTA,
            };
            for (0..4) |l| {
                const g = IQ1S_GRID[idxs[l]];
                const dl = if (l < 2) dl1 else dl2;
                const dst = out_f32[i * 256 + ib * 32 + l * 8 ..][0..8];
                for (0..8) |j| {
                    const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
                    dst[j] = dl * (@as(f32, @floatFromInt(gv)) + deltas[l]);
                }
            }
        }
    }
}

/// Canonical GGML `dequantize_row_mxfp4`.
pub fn dequantRowMxfp4(raw_row: []const u8, out_f32: []f32) !void {
    if ((out_f32.len % MXFP4_BLOCK_ELEMS) != 0) return error.UnalignedKCols;
    const nb = out_f32.len / MXFP4_BLOCK_ELEMS;
    if (raw_row.len != nb * MXFP4_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const blk = raw_row[ib * MXFP4_BLOCK_BYTES ..][0..MXFP4_BLOCK_BYTES];
        const d = e8m0ToF32Half(blk[0]);
        const qs = blk[1..17];
        const dst = out_f32[ib * 32 ..][0..32];
        for (0..16) |j| {
            dst[j] = @as(f32, @floatFromInt(KVALUES_MXFP4[qs[j] & 0x0F])) * d;
            dst[j + 16] = @as(f32, @floatFromInt(KVALUES_MXFP4[qs[j] >> 4])) * d;
        }
    }
}

pub fn dequantRow(kind: GgmlKind, raw_row: []const u8, out_f32: []f32) !void {
    return switch (kind) {
        .iq4_nl => dequantRowIq4Nl(raw_row, out_f32),
        .iq4_xs => dequantRowIq4Xs(raw_row, out_f32),
        .q4_k => dequantRowQ4K(raw_row, out_f32),
        .q5_k => dequantRowQ5K(raw_row, out_f32),
        .q6_k => dequantRowQ6K(raw_row, out_f32),
        .q8_0 => dequantRowQ80(raw_row, out_f32),
        .q2_k => dequantRowQ2K(raw_row, out_f32),
        .q3_k => dequantRowQ3K(raw_row, out_f32),
        .iq2_xxs => dequantRowIq2Xxs(raw_row, out_f32),
        .iq2_xs => dequantRowIq2Xs(raw_row, out_f32),
        .iq2_s => dequantRowIq2S(raw_row, out_f32),
        .iq3_xxs => dequantRowIq3Xxs(raw_row, out_f32),
        .iq3_s => dequantRowIq3S(raw_row, out_f32),
        .iq1_s => dequantRowIq1S(raw_row, out_f32),
        .iq1_m => dequantRowIq1M(raw_row, out_f32),
        .mxfp4 => dequantRowMxfp4(raw_row, out_f32),
    };
}

fn nearestIq4NlIndex(val: f32) u8 {
    var best_idx: u8 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (KVALUES_IQ4NL, 0..) |kv, idx| {
        const diff = @abs(val - @as(f32, @floatFromInt(kv)));
        if (diff < best_err) {
            best_err = diff;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

/// Synthetic encoder producing valid GGML IQ4_NL blocks.
pub fn quantizeRowIq4Nl(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 32) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 32;
    if (out_raw.len != nb * IQ4_NL_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const src = src_f32[ib * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        const d_val: f32 = if (amax > 0.0) amax / 113.0 else 0.0;
        const d_bits = f32ToF16Bits(d_val);
        const d = f16BitsToF32(d_bits);
        const inv: f32 = if (d > 0.0) 1.0 / d else 0.0;
        const dst = out_raw[ib * IQ4_NL_BLOCK_BYTES ..][0..IQ4_NL_BLOCK_BYTES];
        writeU16Le(dst[0..2], d_bits);
        for (0..16) |j| {
            const q0 = nearestIq4NlIndex(src[j] * inv);
            const q1 = nearestIq4NlIndex(src[j + 16] * inv);
            dst[2 + j] = q0 | (q1 << 4);
        }
    }
}

/// Synthetic encoder producing valid GGML IQ4_XS blocks.
pub fn quantizeRowIq4Xs(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ4_XS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_sub_d: f32 = 0.0;
        for (0..8) |ib| {
            var amax: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
            sub_d[ib] = amax / 113.0;
            max_sub_d = @max(max_sub_d, sub_d[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_sub_d > 0.0) max_sub_d / 31.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        var scales_h: u16 = 0;
        var scales_l: [4]u8 = .{ 0, 0, 0, 0 };
        const dst = out_raw[i * IQ4_XS_BLOCK_BYTES ..][0..IQ4_XS_BLOCK_BYTES];
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            var ls_signed: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[ib] / d)) else 1;
            ls_signed = std.math.clamp(ls_signed, 1, 31);
            const ls: u8 = @intCast(ls_signed + 32);
            scales_l[ib / 2] |= (ls & 0x0F) << @intCast(4 * (ib % 2));
            scales_h |= @as(u16, (ls >> 4) & 3) << @intCast(2 * ib);
            const dl = d * @as(f32, @floatFromInt(ls_signed));
            const inv: f32 = if (dl > 0.0) 1.0 / dl else 0.0;
            const sub = blk_src[ib * 32 ..][0..32];
            for (0..16) |j| {
                const q0 = nearestIq4NlIndex(sub[j] * inv);
                const q1 = nearestIq4NlIndex(sub[j + 16] * inv);
                dst[8 + ib * 16 + j] = q0 | (q1 << 4);
            }
        }
        writeU16Le(dst[2..4], scales_h);
        @memcpy(dst[4..8], &scales_l);
    }
}

fn quantizeRowQK4Or5(src_f32: []const f32, out_raw: []u8, is_q5: bool) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    const blk_bytes: usize = if (is_q5) Q5_K_BLOCK_BYTES else Q4_K_BLOCK_BYTES;
    const qmax: f32 = if (is_q5) 31.0 else 15.0;
    const qmax_i: i32 = if (is_q5) 31 else 15;
    if (out_raw.len != nb * blk_bytes) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var sub_m: [8]f32 = undefined;
        var max_d: f32 = 0.0;
        var max_m: f32 = 0.0;
        for (0..8) |ib| {
            var lo: f32 = 0.0;
            var hi: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| {
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            sub_m[ib] = -lo;
            sub_d[ib] = (hi - lo) / qmax;
            max_d = @max(max_d, sub_d[ib]);
            max_m = @max(max_m, sub_m[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / 63.0 else 0.0);
        const dm_bits = f32ToF16Bits(if (max_m > 0.0) max_m / 63.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dmin = f16BitsToF32(dm_bits);
        var sc: [8]u8 = undefined;
        var mn: [8]u8 = undefined;
        for (0..8) |ib| {
            const s_q: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[ib] / d)) else 0;
            const m_q: i32 = if (dmin > 0.0) @intFromFloat(@round(sub_m[ib] / dmin)) else 0;
            sc[ib] = @intCast(std.math.clamp(s_q, 0, 63));
            mn[ib] = @intCast(std.math.clamp(m_q, 0, 63));
        }
        const dst = out_raw[i * blk_bytes ..][0..blk_bytes];
        writeU16Le(dst[0..2], d_bits);
        writeU16Le(dst[2..4], dm_bits);
        var packed_sm: [12]u8 = undefined;
        packScaleMinK4(sc, mn, &packed_sm);
        @memcpy(dst[4..16], &packed_sm);
        const q_off: usize = if (is_q5) 48 else 16;
        if (is_q5) @memset(dst[16..48], 0);
        for (0..4) |c| {
            const is = c * 2;
            const d1 = d * @as(f32, @floatFromInt(sc[is]));
            const m1 = dmin * @as(f32, @floatFromInt(mn[is]));
            const d2 = d * @as(f32, @floatFromInt(sc[is + 1]));
            const m2 = dmin * @as(f32, @floatFromInt(mn[is + 1]));
            const inv1: f32 = if (d1 > 0.0) 1.0 / d1 else 0.0;
            const inv2: f32 = if (d2 > 0.0) 1.0 / d2 else 0.0;
            for (0..32) |l| {
                const v0 = blk_src[c * 64 + l];
                const v1 = blk_src[c * 64 + 32 + l];
                const q0: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((v0 + m1) * inv1))), 0, qmax_i));
                const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((v1 + m2) * inv2))), 0, qmax_i));
                dst[q_off + c * 32 + l] = (q0 & 0xF) | ((q1 & 0xF) << 4);
                if (is_q5) {
                    if ((q0 & 16) != 0) dst[16 + l] |= @as(u8, 1) << @intCast(is);
                    if ((q1 & 16) != 0) dst[16 + l] |= @as(u8, 1) << @intCast(is + 1);
                }
            }
        }
    }
}

pub fn quantizeRowQ4K(src_f32: []const f32, out_raw: []u8) !void {
    return quantizeRowQK4Or5(src_f32, out_raw, false);
}

pub fn quantizeRowQ5K(src_f32: []const f32, out_raw: []u8) !void {
    return quantizeRowQK4Or5(src_f32, out_raw, true);
}

/// Synthetic encoder producing valid GGML Q6_K blocks.
pub fn quantizeRowQ6K(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * Q6_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var max_sub_d: f32 = 0.0;
        for (0..16) |is| {
            var amax: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| amax = @max(amax, @abs(v));
            sub_d[is] = amax / 31.0;
            max_sub_d = @max(max_sub_d, sub_d[is]);
        }
        const d_bits = f32ToF16Bits(if (max_sub_d > 0.0) max_sub_d / 127.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * Q6_K_BLOCK_BYTES ..][0..Q6_K_BLOCK_BYTES];
        @memset(dst[0..192], 0);
        writeU16Le(dst[208..210], d_bits);
        var sc: [16]i8 = undefined;
        for (0..16) |is| {
            const sq: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[is] / d)) else 0;
            sc[is] = @intCast(std.math.clamp(sq, -128, 127));
            dst[192 + is] = @bitCast(sc[is]);
        }
        for (0..2) |hc| {
            const ql = dst[hc * 64 ..][0..64];
            const qh = dst[128 + hc * 32 ..][0..32];
            const sc_h = sc[hc * 8 ..][0..8];
            const sub_src = blk_src[hc * 128 ..][0..128];
            for (0..32) |l| {
                const is = l / 16;
                const d0 = d * @as(f32, @floatFromInt(sc_h[is + 0]));
                const d1 = d * @as(f32, @floatFromInt(sc_h[is + 2]));
                const d2 = d * @as(f32, @floatFromInt(sc_h[is + 4]));
                const d3 = d * @as(f32, @floatFromInt(sc_h[is + 6]));
                const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 0] * (if (d0 != 0.0) 1.0 / d0 else 0.0)))) + 32, 0, 63));
                const q2: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 32] * (if (d1 != 0.0) 1.0 / d1 else 0.0)))) + 32, 0, 63));
                const q3: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 64] * (if (d2 != 0.0) 1.0 / d2 else 0.0)))) + 32, 0, 63));
                const q4: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sub_src[l + 96] * (if (d3 != 0.0) 1.0 / d3 else 0.0)))) + 32, 0, 63));
                ql[l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                ql[l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                qh[l] = ((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) | (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6);
            }
        }
    }
}

/// Synthetic encoder producing valid GGML Q8_0 blocks.
pub fn quantizeRowQ80(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 32) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 32;
    if (out_raw.len != nb * Q8_0_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const src = src_f32[ib * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        const d_bits = f32ToF16Bits(if (amax > 0.0) amax / 127.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const inv: f32 = if (d > 0.0) 1.0 / d else 0.0;
        const dst = out_raw[ib * Q8_0_BLOCK_BYTES ..][0..Q8_0_BLOCK_BYTES];
        writeU16Le(dst[0..2], d_bits);
        for (0..32) |j| {
            const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(src[j] * inv))), -127, 127);
            dst[2 + j] = @bitCast(@as(i8, @intCast(qi)));
        }
    }
}

/// Synthetic encoder producing valid GGML Q2_K blocks.
pub fn quantizeRowQ2K(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * Q2_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var sub_m: [16]f32 = undefined;
        var max_d: f32 = 0.0;
        var max_m: f32 = 0.0;
        for (0..16) |is| {
            var lo: f32 = 0.0;
            var hi: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| {
                lo = @min(lo, v);
                hi = @max(hi, v);
            }
            sub_m[is] = -lo;
            sub_d[is] = (hi - lo) / 3.0;
            max_d = @max(max_d, sub_d[is]);
            max_m = @max(max_m, sub_m[is]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / 15.0 else 0.0);
        const dm_bits = f32ToF16Bits(if (max_m > 0.0) max_m / 15.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dmin = f16BitsToF32(dm_bits);
        const dst = out_raw[i * Q2_K_BLOCK_BYTES ..][0..Q2_K_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[80..82], d_bits);
        writeU16Le(dst[82..84], dm_bits);
        for (0..16) |is| {
            const sq: u8 = @intCast(std.math.clamp(if (d > 0.0) @as(i32, @intFromFloat(@round(sub_d[is] / d))) else 0, 0, 15));
            const mq: u8 = @intCast(std.math.clamp(if (dmin > 0.0) @as(i32, @intFromFloat(@round(sub_m[is] / dmin))) else 0, 0, 15));
            dst[is] = sq | (mq << 4);
        }
        for (0..2) |hc| {
            for (0..4) |j| {
                const shift: u3 = @intCast(j * 2);
                const is0 = hc * 8 + j * 2;
                const is1 = is0 + 1;
                const dl0 = d * @as(f32, @floatFromInt(dst[is0] & 0xF));
                const ml0 = dmin * @as(f32, @floatFromInt(dst[is0] >> 4));
                const dl1 = d * @as(f32, @floatFromInt(dst[is1] & 0xF));
                const ml1 = dmin * @as(f32, @floatFromInt(dst[is1] >> 4));
                const inv0: f32 = if (dl0 > 0.0) 1.0 / dl0 else 0.0;
                const inv1: f32 = if (dl1 > 0.0) 1.0 / dl1 else 0.0;
                for (0..16) |l| {
                    const q0: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((blk_src[is0 * 16 + l] + ml0) * inv0))), 0, 3));
                    const q1: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round((blk_src[is1 * 16 + l] + ml1) * inv1))), 0, 3));
                    dst[16 + hc * 32 + l] |= q0 << shift;
                    dst[16 + hc * 32 + 16 + l] |= q1 << shift;
                }
            }
        }
    }
}

/// Synthetic encoder producing valid GGML Q3_K blocks.
pub fn quantizeRowQ3K(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * Q3_K_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var max_sub_d: f32 = 0.0;
        for (0..16) |is| {
            var amax: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| amax = @max(amax, @abs(v));
            sub_d[is] = amax / 4.0;
            max_sub_d = @max(max_sub_d, sub_d[is]);
        }
        const d_bits = f32ToF16Bits(if (max_sub_d > 0.0) max_sub_d / 31.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * Q3_K_BLOCK_BYTES ..][0..Q3_K_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[108..110], d_bits);
        var sc_u6: [16]u8 = undefined;
        for (0..16) |is| {
            const sq: i32 = if (d > 0.0) @intFromFloat(@round(sub_d[is] / d)) else 0;
            const clamped = std.math.clamp(sq, -32, 31);
            sc_u6[is] = @intCast(clamped + 32);
        }
        // Pack 16 6-bit scales into dst[96..108]
        for (0..8) |j| {
            dst[96 + j] = (sc_u6[j] & 0xF) | ((sc_u6[j + 8] & 0xF) << 4);
        }
        for (0..4) |j| {
            dst[96 + 8 + j] = ((sc_u6[j] >> 4) & 3) |
                (((sc_u6[j + 4] >> 4) & 3) << 2) |
                (((sc_u6[j + 8] >> 4) & 3) << 4) |
                (((sc_u6[j + 12] >> 4) & 3) << 6);
        }
        var m: u8 = 1;
        for (0..2) |hc| {
            for (0..4) |j| {
                const shift: u3 = @intCast(j * 2);
                const is0 = hc * 8 + j * 2;
                const is1 = is0 + 1;
                const dl0 = d * @as(f32, @floatFromInt(@as(i32, sc_u6[is0]) - 32));
                const dl1 = d * @as(f32, @floatFromInt(@as(i32, sc_u6[is1]) - 32));
                const inv0: f32 = if (dl0 != 0.0) 1.0 / dl0 else 0.0;
                const inv1: f32 = if (dl1 != 0.0) 1.0 / dl1 else 0.0;
                for (0..16) |l| {
                    const q0: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(blk_src[is0 * 16 + l] * inv0))), -4, 3);
                    const q1: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(blk_src[is1 * 16 + l] * inv1))), -4, 3);
                    const uq0: u8 = @intCast(q0 + 4);
                    const uq1: u8 = @intCast(q1 + 4);
                    dst[32 + hc * 32 + l] |= (uq0 & 3) << shift;
                    dst[32 + hc * 32 + 16 + l] |= (uq1 & 3) << shift;
                    if ((uq0 & 4) != 0) dst[l] |= m;
                    if ((uq1 & 4) != 0) dst[16 + l] |= m;
                }
                m <<= 1;
            }
        }
    }
}

fn bestGrid8(vals: []const f32, grid_table: []const u64, parity_signs: bool) struct { idx: u16, signs: u8 } {
    var best_idx: u16 = 0;
    var best_sgn: u8 = 0;
    var best_err: f32 = std.math.inf(f32);
    var s8_raw: u8 = 0;
    for (0..8) |j| {
        if (vals[j] < 0.0) s8_raw |= @as(u8, 1) << @intCast(j);
    }
    const s_code: u8 = if (parity_signs) (s8_raw & 0x7F) else s8_raw;
    const eff_sgn: u8 = if (parity_signs) KSIGNS_IQ2XS[s_code] else s8_raw;
    for (grid_table, 0..) |g, idx| {
        var err: f32 = 0.0;
        for (0..8) |j| {
            const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
            const sv: f32 = if ((eff_sgn & KMASK_IQ2XS[j]) != 0) -gv else gv;
            const d = vals[j] - sv;
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_idx = @intCast(idx);
            best_sgn = s_code;
        }
    }
    return .{ .idx = best_idx, .signs = best_sgn };
}

fn bestGrid4Pair(vals: []const f32, grid_table: []const u32, parity_signs: bool) struct { idx0: u16, idx1: u16, signs: u8 } {
    var s8_raw: u8 = 0;
    for (0..8) |j| {
        if (vals[j] < 0.0) s8_raw |= @as(u8, 1) << @intCast(j);
    }
    const s_code: u8 = if (parity_signs) (s8_raw & 0x7F) else s8_raw;
    const eff_sgn: u8 = if (parity_signs) KSIGNS_IQ2XS[s_code] else s8_raw;
    var best0: u16 = 0;
    var best1: u16 = 0;
    var err0: f32 = std.math.inf(f32);
    var err1: f32 = std.math.inf(f32);
    for (grid_table, 0..) |g, idx| {
        var e0: f32 = 0.0;
        var e1: f32 = 0.0;
        for (0..4) |j| {
            const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
            const d0 = vals[j] - (if ((eff_sgn & KMASK_IQ2XS[j]) != 0) -gv else gv);
            const d1 = vals[j + 4] - (if ((eff_sgn & KMASK_IQ2XS[j + 4]) != 0) -gv else gv);
            e0 += d0 * d0;
            e1 += d1 * d1;
        }
        if (e0 < err0) {
            err0 = e0;
            best0 = @intCast(idx);
        }
        if (e1 < err1) {
            err1 = e1;
            best1 = @intCast(idx);
        }
    }
    return .{ .idx0 = best0, .idx1 = best1, .signs = s_code };
}

fn bestGridIq1(vals: []const f32, delta: f32) u16 {
    var best_idx: u16 = 0;
    var best_err: f32 = std.math.inf(f32);
    // Stride through all 2048 entries for exact synthetic test quality
    for (IQ1S_GRID, 0..) |g, idx| {
        var err: f32 = 0.0;
        for (0..8) |j| {
            const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
            const d = vals[j] - (@as(f32, @floatFromInt(gv)) + delta);
            err += d * d;
        }
        if (err < best_err) {
            best_err = err;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

/// Synthetic encoder producing valid GGML IQ2_XXS blocks.
pub fn quantizeRowIq2Xxs(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ2_XXS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..8) |ib| {
            var amax: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
            sub_d[ib] = amax / 43.0;
            max_d = @max(max_d, sub_d[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / (15.5 * 0.25) else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ2_XXS_BLOCK_BYTES ..][0..IQ2_XXS_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            const sc_f: f32 = if (d > 0.0) (sub_d[ib] / (d * 0.25) - 0.5) else 0.0;
            const ls: u32 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 15));
            const db = d * (0.5 + @as(f32, @floatFromInt(ls))) * 0.25;
            const inv: f32 = if (db > 0.0) 1.0 / db else 0.0;
            var aux0: u32 = 0;
            var aux1: u32 = ls << 28;
            for (0..4) |l| {
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const b = bestGrid8(&scaled, &IQ2XXS_GRID, true);
                aux0 |= @as(u32, b.idx & 0xFF) << @intCast(l * 8);
                aux1 |= @as(u32, b.signs & 0x7F) << @intCast(l * 7);
            }
            writeU32Le(dst[2 + ib * 8 ..][0..4], aux0);
            writeU32Le(dst[2 + ib * 8 + 4 ..][0..4], aux1);
        }
    }
}

/// Synthetic encoder producing valid GGML IQ2_XS blocks.
pub fn quantizeRowIq2Xs(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ2_XS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..16) |is| {
            var amax: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| amax = @max(amax, @abs(v));
            sub_d[is] = amax / 43.0;
            max_d = @max(max_d, sub_d[is]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / (15.5 * 0.25) else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ2_XS_BLOCK_BYTES ..][0..IQ2_XS_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            var ls: [2]u8 = undefined;
            for (0..2) |h| {
                const sc_f: f32 = if (d > 0.0) (sub_d[ib * 2 + h] / (d * 0.25) - 0.5) else 0.0;
                ls[h] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 15));
            }
            dst[66 + ib] = ls[0] | (ls[1] << 4);
            for (0..4) |l| {
                const db = d * (0.5 + @as(f32, @floatFromInt(ls[l / 2]))) * 0.25;
                const inv: f32 = if (db > 0.0) 1.0 / db else 0.0;
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const b = bestGrid8(&scaled, &IQ2XS_GRID, true);
                const q16: u16 = (b.idx & 511) | (@as(u16, b.signs & 0x7F) << 9);
                writeU16Le(dst[2 + (ib * 4 + l) * 2 ..][0..2], q16);
            }
        }
    }
}

/// Synthetic encoder producing valid GGML IQ2_S blocks.
pub fn quantizeRowIq2S(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ2_S_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..16) |is| {
            var amax: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| amax = @max(amax, @abs(v));
            sub_d[is] = amax / 43.0;
            max_d = @max(max_d, sub_d[is]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / (15.5 * 0.25) else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ2_S_BLOCK_BYTES ..][0..IQ2_S_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            var ls: [2]u8 = undefined;
            for (0..2) |h| {
                const sc_f: f32 = if (d > 0.0) (sub_d[ib * 2 + h] / (d * 0.25) - 0.5) else 0.0;
                ls[h] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 15));
            }
            dst[74 + ib] = ls[0] | (ls[1] << 4);
            var qh_b: u8 = 0;
            for (0..4) |l| {
                const db = d * (0.5 + @as(f32, @floatFromInt(ls[l / 2]))) * 0.25;
                const inv: f32 = if (db > 0.0) 1.0 / db else 0.0;
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const b = bestGrid8(&scaled, &IQ2S_GRID, false);
                dst[2 + ib * 4 + l] = @intCast(b.idx & 0xFF);
                dst[34 + ib * 4 + l] = b.signs;
                qh_b |= @as(u8, @intCast((b.idx >> 8) & 3)) << @intCast(2 * l);
            }
            dst[66 + ib] = qh_b;
        }
    }
}

/// Synthetic encoder producing valid GGML IQ3_XXS blocks.
pub fn quantizeRowIq3Xxs(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ3_XXS_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..8) |ib| {
            var amax: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
            sub_d[ib] = amax / 62.0;
            max_d = @max(max_d, sub_d[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / (15.5 * 0.5) else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ3_XXS_BLOCK_BYTES ..][0..IQ3_XXS_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            const sc_f: f32 = if (d > 0.0) (sub_d[ib] / (d * 0.5) - 0.5) else 0.0;
            const ls: u32 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 15));
            const db = d * (0.5 + @as(f32, @floatFromInt(ls))) * 0.5;
            const inv: f32 = if (db > 0.0) 1.0 / db else 0.0;
            var aux32: u32 = ls << 28;
            for (0..4) |l| {
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const b = bestGrid4Pair(&scaled, &IQ3XXS_GRID, true);
                dst[2 + ib * 8 + 2 * l + 0] = @intCast(b.idx0 & 0xFF);
                dst[2 + ib * 8 + 2 * l + 1] = @intCast(b.idx1 & 0xFF);
                aux32 |= @as(u32, b.signs & 0x7F) << @intCast(7 * l);
            }
            writeU32Le(dst[66 + ib * 4 ..][0..4], aux32);
        }
    }
}

/// Synthetic encoder producing valid GGML IQ3_S blocks.
pub fn quantizeRowIq3S(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ3_S_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..8) |ib| {
            var amax: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
            sub_d[ib] = amax / 15.0;
            max_d = @max(max_d, sub_d[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / 31.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ3_S_BLOCK_BYTES ..][0..IQ3_S_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            const sc_f: f32 = if (d > 0.0) ((sub_d[ib] / d - 1.0) * 0.5) else 0.0;
            const ls: u8 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 15));
            dst[106 + ib / 2] |= ls << @intCast(4 * (ib & 1));
            const db = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, ls)));
            const inv: f32 = if (db > 0.0) 1.0 / db else 0.0;
            var qh_b: u8 = 0;
            for (0..4) |l| {
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const b = bestGrid4Pair(&scaled, &IQ3S_GRID, false);
                dst[2 + ib * 8 + 2 * l + 0] = @intCast(b.idx0 & 0xFF);
                dst[2 + ib * 8 + 2 * l + 1] = @intCast(b.idx1 & 0xFF);
                dst[74 + ib * 4 + l] = b.signs;
                qh_b |= @as(u8, @intCast((b.idx0 >> 8) & 1)) << @intCast(2 * l + 0);
                qh_b |= @as(u8, @intCast((b.idx1 >> 8) & 1)) << @intCast(2 * l + 1);
            }
            dst[66 + ib] = qh_b;
        }
    }
}

/// Synthetic encoder producing valid GGML IQ1_S blocks.
pub fn quantizeRowIq1S(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ1_S_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [8]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..8) |ib| {
            var amax: f32 = 0.0;
            for (blk_src[ib * 32 ..][0..32]) |v| amax = @max(amax, @abs(v));
            sub_d[ib] = amax / 1.125;
            max_d = @max(max_d, sub_d[ib]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / 15.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ1_S_BLOCK_BYTES ..][0..IQ1_S_BLOCK_BYTES];
        @memset(dst, 0);
        writeU16Le(dst[0..2], d_bits);
        for (0..8) |ib| {
            const sc_f: f32 = if (d > 0.0) ((sub_d[ib] / d - 1.0) * 0.5) else 0.0;
            const ls: u16 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 7));
            const dl = d * @as(f32, @floatFromInt(2 * ls + 1));
            const inv: f32 = if (dl > 0.0) 1.0 / dl else 0.0;
            const delta_neg = ((ib & 1) == 1);
            const delta: f32 = if (delta_neg) -IQ1S_DELTA else IQ1S_DELTA;
            var qh_ib: u16 = (ls << 12) | (if (delta_neg) @as(u16, 0x8000) else @as(u16, 0));
            for (0..4) |l| {
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const idx = bestGridIq1(&scaled, delta);
                dst[2 + ib * 4 + l] = @intCast(idx & 0xFF);
                qh_ib |= ((idx >> 8) & 7) << @intCast(3 * l);
            }
            writeU16Le(dst[34 + ib * 2 ..][0..2], qh_ib);
        }
    }
}

/// Synthetic encoder producing valid GGML IQ1_M blocks.
pub fn quantizeRowIq1M(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 256) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 256;
    if (out_raw.len != nb * IQ1_M_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |i| {
        const blk_src = src_f32[i * 256 ..][0..256];
        var sub_d: [16]f32 = undefined;
        var max_d: f32 = 0.0;
        for (0..16) |is| {
            var amax: f32 = 0.0;
            for (blk_src[is * 16 ..][0..16]) |v| amax = @max(amax, @abs(v));
            sub_d[is] = amax / 1.125;
            max_d = @max(max_d, sub_d[is]);
        }
        const d_bits = f32ToF16Bits(if (max_d > 0.0) max_d / 15.0 else 0.0);
        const d = f16BitsToF32(d_bits);
        const dst = out_raw[i * IQ1_M_BLOCK_BYTES ..][0..IQ1_M_BLOCK_BYTES];
        @memset(dst, 0);
        var sc_arr = [4]u16{
            (d_bits & 0x000F) << 12,
            (d_bits & 0x00F0) << 8,
            (d_bits & 0x0F00) << 4,
            d_bits & 0xF000,
        };
        for (0..8) |ib| {
            var ls: [2]u16 = undefined;
            for (0..2) |h| {
                const sc_f: f32 = if (d > 0.0) ((sub_d[ib * 2 + h] / d - 1.0) * 0.5) else 0.0;
                ls[h] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(sc_f))), 0, 7));
            }
            const sh: u4 = @intCast(6 * (ib % 2));
            sc_arr[ib / 2] |= (ls[0] << sh) | (ls[1] << (sh + 3));
            for (0..4) |l| {
                const dl = d * @as(f32, @floatFromInt(2 * ls[l / 2] + 1));
                const inv: f32 = if (dl > 0.0) 1.0 / dl else 0.0;
                const delta_neg = (((ib + l) & 1) == 1);
                const delta: f32 = if (delta_neg) -IQ1S_DELTA else IQ1S_DELTA;
                var scaled: [8]f32 = undefined;
                for (0..8) |j| scaled[j] = blk_src[ib * 32 + l * 8 + j] * inv;
                const idx = bestGridIq1(&scaled, delta);
                dst[ib * 4 + l] = @intCast(idx & 0xFF);
                const nib: u8 = @intCast(((idx >> 8) & 7) | (if (delta_neg) @as(u16, 8) else @as(u16, 0)));
                dst[32 + ib * 2 + (l / 2)] |= nib << @intCast(4 * (l & 1));
            }
        }
        for (0..4) |w| writeU16Le(dst[48 + w * 2 ..][0..2], sc_arr[w]);
    }
}

fn nearestMxfp4Index(val: f32) u8 {
    var best_idx: u8 = 0;
    var best_err: f32 = std.math.inf(f32);
    for (KVALUES_MXFP4, 0..) |kv, idx| {
        const diff = @abs(val - @as(f32, @floatFromInt(kv)));
        if (diff < best_err) {
            best_err = diff;
            best_idx = @intCast(idx);
        }
    }
    return best_idx;
}

/// Synthetic encoder producing valid GGML MXFP4 blocks.
pub fn quantizeRowMxfp4(src_f32: []const f32, out_raw: []u8) !void {
    if ((src_f32.len % 32) != 0) return error.UnalignedKCols;
    const nb = src_f32.len / 32;
    if (out_raw.len != nb * MXFP4_BLOCK_BYTES) return error.InvalidRawLength;
    for (0..nb) |ib| {
        const src = src_f32[ib * 32 ..][0..32];
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        const e: u8 = if (amax > 0.0) blk: {
            const exp_f = @ceil(@log2(amax / 6.0));
            const ei = std.math.clamp(@as(i32, @intFromFloat(exp_f)) + 127, 0, 254);
            break :blk @intCast(ei);
        } else 0;
        const d = e8m0ToF32Half(e);
        const inv: f32 = if (d > 0.0) 1.0 / d else 0.0;
        const dst = out_raw[ib * MXFP4_BLOCK_BYTES ..][0..MXFP4_BLOCK_BYTES];
        dst[0] = e;
        for (0..16) |j| {
            const q0 = nearestMxfp4Index(src[j] * inv);
            const q1 = nearestMxfp4Index(src[j + 16] * inv);
            dst[1 + j] = q0 | (q1 << 4);
        }
    }
}

pub fn quantizeRow(kind: GgmlKind, src_f32: []const f32, out_raw: []u8) !void {
    return switch (kind) {
        .iq4_nl => quantizeRowIq4Nl(src_f32, out_raw),
        .iq4_xs => quantizeRowIq4Xs(src_f32, out_raw),
        .q4_k => quantizeRowQ4K(src_f32, out_raw),
        .q5_k => quantizeRowQ5K(src_f32, out_raw),
        .q6_k => quantizeRowQ6K(src_f32, out_raw),
        .q8_0 => quantizeRowQ80(src_f32, out_raw),
        .q2_k => quantizeRowQ2K(src_f32, out_raw),
        .q3_k => quantizeRowQ3K(src_f32, out_raw),
        .iq2_xxs => quantizeRowIq2Xxs(src_f32, out_raw),
        .iq2_xs => quantizeRowIq2Xs(src_f32, out_raw),
        .iq2_s => quantizeRowIq2S(src_f32, out_raw),
        .iq3_xxs => quantizeRowIq3Xxs(src_f32, out_raw),
        .iq3_s => quantizeRowIq3S(src_f32, out_raw),
        .iq1_s => quantizeRowIq1S(src_f32, out_raw),
        .iq1_m => quantizeRowIq1M(src_f32, out_raw),
        .mxfp4 => quantizeRowMxfp4(src_f32, out_raw),
    };
}

pub const RepackedGgmlSlice = struct {
    qs_bytes: []u8,
    d_bytes: []u8,
    scales_bytes: []u8,
    aux_bytes: []u8,
    r_logical: u32,
    r_total: u32,
    k_cols: u32,
    kind: GgmlKind,
    flags: u32 = 0,

    pub fn deinit(self: *RepackedGgmlSlice, allocator: std.mem.Allocator) void {
        if (self.qs_bytes.len > 0) allocator.free(self.qs_bytes);
        if (self.d_bytes.len > 0) allocator.free(self.d_bytes);
        if (self.scales_bytes.len > 0) allocator.free(self.scales_bytes);
        if (self.aux_bytes.len > 0) allocator.free(self.aux_bytes);
        self.* = undefined;
    }
};

fn repackBlockIntoSlot(
    kind: GgmlKind,
    blk: []const u8,
    rg: usize,
    kb: usize,
    r64: usize,
    n_kb: usize,
    qs_bytes: []u8,
    d_bytes: []u8,
    scales_bytes: []u8,
    aux_bytes: []u8,
) void {
    const blk_idx = rg * n_kb + kb;
    const qs_words = kind.qsWordsPerBlk();
    const sc_words = kind.scalesWordsPerBlk();
    const aux_words = kind.auxWordsPerBlk();

    switch (kind) {
        .iq4_nl => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..4) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
        },
        .q8_0 => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..8) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
        },
        .iq4_xs => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            const scales_h = readU16Le(blk[2..4]);
            const scales_l = blk[4..8];
            var sc_words_v: [2]u32 = .{ 0, 0 };
            for (0..8) |ib| {
                const ls_lo: i32 = @intCast((scales_l[ib / 2] >> @intCast(4 * (ib % 2))) & 0x0F);
                const ls_hi: i32 = @intCast(((scales_h >> @intCast(2 * ib)) & 3) << 4);
                const s8: u8 = @bitCast(@as(i8, @intCast((ls_lo | ls_hi) - 32)));
                sc_words_v[ib >> 2] |= @as(u32, s8) << @intCast((ib & 3) * 8);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sc_words_v[w]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[8 + w * 4 ..][0..4]);
            }
        },
        .q4_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4], blk[0..4]);
            const sc_raw = blk[4..16];
            var sc_w: [4]u32 = .{ 0, 0, 0, 0 };
            for (0..8) |ib| {
                const sm = getScaleMinK4(ib, sc_raw);
                sc_w[ib >> 2] |= @as(u32, sm.sc) << @intCast((ib & 3) * 8);
                sc_w[2 + (ib >> 2)] |= @as(u32, sm.m) << @intCast((ib & 3) * 8);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sc_w[w]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[16 + w * 4 ..][0..4]);
            }
        },
        .q5_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4], blk[0..4]);
            const sc_raw = blk[4..16];
            var sc_w: [4]u32 = .{ 0, 0, 0, 0 };
            for (0..8) |ib| {
                const sm = getScaleMinK4(ib, sc_raw);
                sc_w[ib >> 2] |= @as(u32, sm.sc) << @intCast((ib & 3) * 8);
                sc_w[2 + (ib >> 2)] |= @as(u32, sm.m) << @intCast((ib & 3) * 8);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sc_w[w]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[16 + w * 4 ..][0..4]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[48 + w * 4 ..][0..4]);
            }
        },
        .q6_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[208..210]);
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                @memcpy(scales_bytes[slot..][0..4], blk[192 + w * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[128 + w * 4 ..][0..4]);
            }
            for (0..32) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[w * 4 ..][0..4]);
            }
        },
        .q2_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4], blk[80..84]);
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                @memcpy(scales_bytes[slot..][0..4], blk[w * 4 ..][0..4]);
            }
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[16 + w * 4 ..][0..4]);
            }
        },
        .q3_k => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[108..110]);
            const sc_raw_words = unpackQ3KScales(blk[96..108]);
            for (0..sc_words) |w| {
                // Convert unsigned 6-bit [0..63] to signed int8 [-32..+31]
                const sw = (sc_raw_words[w] +% 0x60606060) ^ 0x80808080;
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                writeU32Le(scales_bytes[slot..][0..4], sw);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[w * 4 ..][0..4]);
            }
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[32 + w * 4 ..][0..4]);
            }
        },
        .iq2_xxs => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
        },
        .iq2_xs => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                @memcpy(scales_bytes[slot..][0..4], blk[66 + w * 4 ..][0..4]);
            }
        },
        .iq2_s => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..8) |ib| {
                const slot0 = ((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4;
                const slot1 = ((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot0..][0..4], blk[2 + ib * 4 ..][0..4]);
                @memcpy(qs_bytes[slot1..][0..4], blk[34 + ib * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[66 + w * 4 ..][0..4]);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                @memcpy(scales_bytes[slot..][0..4], blk[74 + w * 4 ..][0..4]);
            }
        },
        .iq3_xxs => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[66 + w * 4 ..][0..4]);
            }
        },
        .iq3_s => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..8) |ib| {
                const s0 = ((blk_idx * qs_words + ib * 3 + 0) * 64 + r64) * 4;
                const s1 = ((blk_idx * qs_words + ib * 3 + 1) * 64 + r64) * 4;
                const s2 = ((blk_idx * qs_words + ib * 3 + 2) * 64 + r64) * 4;
                @memcpy(qs_bytes[s0..][0..4], blk[2 + ib * 8 ..][0..4]);
                @memcpy(qs_bytes[s1..][0..4], blk[2 + ib * 8 + 4 ..][0..4]);
                @memcpy(qs_bytes[s2..][0..4], blk[74 + ib * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[66 + w * 4 ..][0..4]);
            }
            const sc_slot = (blk_idx * sc_words * 64 + r64) * 4;
            @memcpy(scales_bytes[sc_slot..][0..4], blk[106..110]);
        },
        .iq1_s => {
            @memcpy(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], blk[0..2]);
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[2 + w * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[34 + w * 4 ..][0..4]);
            }
        },
        .iq1_m => {
            const sc0 = readU16Le(blk[48..50]);
            const sc1 = readU16Le(blk[50..52]);
            const sc2 = readU16Le(blk[52..54]);
            const sc3 = readU16Le(blk[54..56]);
            const d_bits: u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0) | ((sc2 >> 4) & 0x0F00) | (sc3 & 0xF000);
            writeU16Le(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], d_bits);
            for (0..qs_words) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[w * 4 ..][0..4]);
            }
            for (0..aux_words) |w| {
                const slot = ((blk_idx * aux_words + w) * 64 + r64) * 4;
                @memcpy(aux_bytes[slot..][0..4], blk[32 + w * 4 ..][0..4]);
            }
            for (0..sc_words) |w| {
                const slot = ((blk_idx * sc_words + w) * 64 + r64) * 4;
                @memcpy(scales_bytes[slot..][0..4], blk[48 + w * 4 ..][0..4]);
            }
        },
        .mxfp4 => {
            writeU16Le(d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2], @as(u16, blk[0]));
            for (0..4) |w| {
                const slot = ((blk_idx * qs_words + w) * 64 + r64) * 4;
                @memcpy(qs_bytes[slot..][0..4], blk[1 + w * 4 ..][0..4]);
            }
        },
    }
}

/// Repacks `[row_start .. row_start + row_count, col_start .. col_start + k_slice]`
/// from raw GGML rows `[R, full_k_cols]` into K-first R_GROUP=64 SoA arrays.
pub fn repackSlice(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    row_start: u32,
    row_count: u32,
    full_k_cols: u32,
    col_start: u32,
    k_slice: u32,
) !RepackedGgmlSlice {
    return repackSliceImpl(allocator, kind, raw, row_start, row_count, full_k_cols, col_start, k_slice, 0);
}

fn unpermuteInterleavedRopeRow(lr: usize, unpermute_head_dim: u32) usize {
    if (unpermute_head_dim == 0) return lr;
    const hd: usize = unpermute_head_dim;
    const half = hd / 2;
    const h_base = (lr / hd) * hd;
    const in_h = lr % hd;
    return if (in_h < half) h_base + in_h * 2 else h_base + (in_h - half) * 2 + 1;
}

fn repackSliceImpl(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    row_start: u32,
    row_count: u32,
    full_k_cols: u32,
    col_start: u32,
    k_slice: u32,
    unpermute_head_dim: u32,
) !RepackedGgmlSlice {
    const bk = kind.blkElems();
    if (full_k_cols == 0 or (full_k_cols % bk) != 0) return error.UnalignedKCols;
    if (k_slice == 0 or (col_start % bk) != 0 or (k_slice % bk) != 0) return error.UnalignedKCols;
    if (col_start + k_slice > full_k_cols) return error.SliceOutOfBounds;
    if (unpermute_head_dim != 0) {
        if ((unpermute_head_dim % 2) != 0 or (row_count % unpermute_head_dim) != 0) {
            return error.InvalidRopeHeadDim;
        }
    }

    const full_row_bytes = try kind.rowRawBytes(full_k_cols);
    const total_rows = raw.len / full_row_bytes;
    if (raw.len != total_rows * full_row_bytes) return error.InvalidRawLength;
    if (row_start + row_count > total_rows) return error.SliceOutOfBounds;

    const r_total = ((row_count + ROW_GROUP - 1) / ROW_GROUP) * ROW_GROUP;
    const rg_cnt: usize = @intCast(r_total / ROW_GROUP);
    const n_kb: usize = @intCast(k_slice / bk);
    const total_blks = rg_cnt * n_kb;
    const kb_off: usize = @intCast(col_start / bk);
    const blk_bytes = kind.rawBlockBytes();

    const qs_bytes = try allocator.alloc(u8, total_blks * kind.qsWordsPerBlk() * 64 * 4);
    errdefer allocator.free(qs_bytes);
    @memset(qs_bytes, 0);

    const d_bytes = try allocator.alloc(u8, total_blks * 64 * kind.dWordBytes());
    errdefer allocator.free(d_bytes);
    @memset(d_bytes, 0);

    const scales_len = total_blks * kind.scalesWordsPerBlk() * 64 * 4;
    const scales_bytes: []u8 = if (scales_len > 0) try allocator.alloc(u8, scales_len) else &.{};
    errdefer if (scales_bytes.len > 0) allocator.free(scales_bytes);
    if (scales_bytes.len > 0) @memset(scales_bytes, 0);

    const aux_len = total_blks * kind.auxWordsPerBlk() * 64 * 4;
    const aux_bytes: []u8 = if (aux_len > 0) try allocator.alloc(u8, aux_len) else &.{};
    errdefer if (aux_bytes.len > 0) allocator.free(aux_bytes);
    if (aux_bytes.len > 0) @memset(aux_bytes, 0);

    for (0..row_count) |lr| {
        const mapped_lr = unpermuteInterleavedRopeRow(lr, unpermute_head_dim);
        const src_row = raw[@as(usize, row_start + @as(u32, @intCast(mapped_lr))) * full_row_bytes ..][0..full_row_bytes];
        const rg = lr / ROW_GROUP;
        const r64 = lr % ROW_GROUP;
        for (0..n_kb) |kb| {
            const blk = src_row[(kb_off + kb) * blk_bytes ..][0..blk_bytes];
            repackBlockIntoSlot(kind, blk, rg, kb, r64, n_kb, qs_bytes, d_bytes, scales_bytes, aux_bytes);
        }
    }

    return .{
        .qs_bytes = qs_bytes,
        .d_bytes = d_bytes,
        .scales_bytes = scales_bytes,
        .aux_bytes = aux_bytes,
        .r_logical = row_count,
        .r_total = r_total,
        .k_cols = k_slice,
        .kind = kind,
    };
}

/// Repacks concatenated row slices `[row_start_a..+count_a ; row_start_b..+count_b]`
/// (same GgmlKind, e.g. `w13 = [gate; up]` or `idx_qk = [q; k]`).
pub fn repackConcatRows(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw_a: []const u8,
    raw_b: []const u8,
    k_cols: u32,
) !RepackedGgmlSlice {
    const row_bytes = try kind.rowRawBytes(k_cols);
    const rows_a: u32 = @intCast(raw_a.len / row_bytes);
    const rows_b: u32 = @intCast(raw_b.len / row_bytes);
    const combined = try allocator.alloc(u8, raw_a.len + raw_b.len);
    defer allocator.free(combined);
    @memcpy(combined[0..raw_a.len], raw_a);
    @memcpy(combined[raw_a.len..], raw_b);
    return repackSlice(allocator, kind, combined, 0, rows_a + rows_b, k_cols, 0, k_cols);
}

pub fn repack(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    r_logical: u32,
    k_cols: u32,
) !RepackedGgmlSlice {
    return repackSlice(allocator, kind, raw, 0, r_logical, k_cols, 0, k_cols);
}

pub fn repackFromGgufTensor(
    allocator: std.mem.Allocator,
    gf: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
) !RepackedGgmlSlice {
    return repackFromGgufTensorUnpermuteRope(allocator, gf, info, 0);
}

/// Repacks a 2D GGUF tensor and optionally converts llama.cpp interleaved RoPE
/// head rows `[0, hd/2, 1, hd/2+1, ...]` back to NeoX split-half order `[0..hd-1]`.
pub fn repackFromGgufTensorUnpermuteRope(
    allocator: std.mem.Allocator,
    gf: *const gguf.GgufFile,
    info: *const gguf.TensorInfo,
    unpermute_head_dim: u32,
) !RepackedGgmlSlice {
    if (info.n_dims != 2) return error.Expected2DTensor;
    const k_cols: u32 = @intCast(info.dims[0]);
    const r_logical: u32 = @intCast(info.dims[1]);
    const kind = GgmlKind.fromGgufType(info.ggml_type) orelse return error.UnsupportedGgmlType;
    return repackSliceImpl(allocator, kind, gf.tensorData(info), 0, r_logical, k_cols, 0, k_cols, unpermute_head_dim);
}

/// Decodes repacked `K-first R_GROUP=64` data back to dense F32 `[r_total, k_cols]` for parity testing.
pub fn dequantRepackedToF32(rep: *const RepackedGgmlSlice, out_f32: []f32) !void {
    if (out_f32.len != @as(usize, rep.r_total) * rep.k_cols) return error.InvalidOutputSize;
    const bk = rep.kind.blkElems();
    const rg_cnt: usize = @intCast(rep.r_total / ROW_GROUP);
    const n_kb: usize = @intCast(rep.k_cols / bk);
    const qs_words = rep.kind.qsWordsPerBlk();
    const sc_words = rep.kind.scalesWordsPerBlk();
    const aux_words = rep.kind.auxWordsPerBlk();

    for (0..rg_cnt) |rg| {
        for (0..ROW_GROUP) |r64| {
            const row = rg * ROW_GROUP + r64;
            const out_row = out_f32[row * rep.k_cols ..][0..rep.k_cols];
            for (0..n_kb) |kb| {
                const blk_idx = rg * n_kb + kb;
                switch (rep.kind) {
                    .iq4_nl => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const dst = out_row[kb * 32 ..][0..32];
                        for (0..4) |w| {
                            const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + w) * 64 + r64) * 4 ..][0..4]);
                            for (0..4) |b| {
                                const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                dst[w * 4 + b] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte & 0xF]));
                                dst[16 + w * 4 + b] = d * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte >> 4]));
                            }
                        }
                    },
                    .q8_0 => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const dst = out_row[kb * 32 ..][0..32];
                        for (0..8) |w| {
                            const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + w) * 64 + r64) * 4 ..][0..4]);
                            for (0..4) |b| {
                                const qv: i8 = @bitCast(@as(u8, @intCast((qw >> @intCast(b * 8)) & 0xFF)));
                                dst[w * 4 + b] = d * @as(f32, @floatFromInt(qv));
                            }
                        }
                    },
                    .iq4_xs => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const sc0 = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 0) * 64 + r64) * 4 ..][0..4]);
                        const sc1 = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 1) * 64 + r64) * 4 ..][0..4]);
                        for (0..8) |ib| {
                            const sc_w = if (ib < 4) sc0 else sc1;
                            const s8: i8 = @bitCast(@as(u8, @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF)));
                            const dl = d * @as(f32, @floatFromInt(s8));
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |j| {
                                const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 4 + j) * 64 + r64) * 4 ..][0..4]);
                                for (0..4) |b| {
                                    const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                    dst[j * 4 + b] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte & 0xF]));
                                    dst[16 + j * 4 + b] = dl * @as(f32, @floatFromInt(KVALUES_IQ4NL[byte >> 4]));
                                }
                            }
                        }
                    },
                    .q4_k, .q5_k => {
                        const dm_w = readU32Le(rep.d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4]);
                        const d = f16BitsToF32(@intCast(dm_w & 0xFFFF));
                        const dmin = f16BitsToF32(@intCast(dm_w >> 16));
                        const is_q5 = (rep.kind == .q5_k);
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const mn_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 2 + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const sc: f32 = @floatFromInt((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const mn: f32 = @floatFromInt((mn_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const dl = d * sc;
                            const ml = dmin * mn;
                            const chunk = ib >> 1;
                            const nib_shift: u5 = if ((ib & 1) != 0) 4 else 0;
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..8) |j| {
                                const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + chunk * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const hw = if (is_q5) readU32Le(rep.aux_bytes[((blk_idx * aux_words + j) * 64 + r64) * 4 ..][0..4]) else 0;
                                for (0..4) |b| {
                                    const s: u5 = @intCast(b * 8);
                                    var q: i32 = @intCast(((qw >> s) >> nib_shift) & 0xF);
                                    if (is_q5 and (((hw >> s) >> @intCast(ib)) & 1) != 0) q += 16;
                                    dst[j * 4 + b] = dl * @as(f32, @floatFromInt(q)) - ml;
                                }
                            }
                        }
                    },
                    .q6_k => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const hc = ib >> 2;
                            const q_hi_nib = (ib >> 1) & 1;
                            const p = ib & 1;
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + hc * 2 + q_hi_nib) * 64 + r64) * 4 ..][0..4]);
                            const sc0: f32 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 0) * 8)) & 0xFF)))));
                            const sc1: f32 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 1) * 8)) & 0xFF)))));
                            const nib_shift: u5 = if (q_hi_nib != 0) 4 else 0;
                            const hbit_idx: u5 = @intCast((ib & 3) * 2);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..8) |j| {
                                const ql = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 16 + p * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const qh = readU32Le(rep.aux_bytes[((blk_idx * aux_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const sc_eff = if (j < 4) sc0 else sc1;
                                for (0..4) |b| {
                                    const s: u5 = @intCast(b * 8);
                                    const lo4: u32 = ((ql >> s) >> nib_shift) & 0xF;
                                    const hi2: u32 = (((qh >> s) >> hbit_idx) & 3) << 4;
                                    const q: i32 = @as(i32, @intCast(lo4 | hi2)) - 32;
                                    dst[j * 4 + b] = d * sc_eff * @as(f32, @floatFromInt(q));
                                }
                            }
                        }
                    },
                    .q2_k => {
                        const dm_w = readU32Le(rep.d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4]);
                        const d = f16BitsToF32(@intCast(dm_w & 0xFFFF));
                        const dmin = f16BitsToF32(@intCast(dm_w >> 16));
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                            const pair_sh: u5 = @intCast((ib & 1) * 16);
                            const b0: u8 = @intCast((sc_w >> pair_sh) & 0xFF);
                            const b1: u8 = @intCast((sc_w >> (pair_sh + 8)) & 0xFF);
                            const dl0 = d * @as(f32, @floatFromInt(b0 & 0xF));
                            const ml0 = dmin * @as(f32, @floatFromInt(b0 >> 4));
                            const dl1 = d * @as(f32, @floatFromInt(b1 & 0xF));
                            const ml1 = dmin * @as(f32, @floatFromInt(b1 >> 4));
                            const hc = ib >> 2;
                            const shift: u5 = @intCast((ib & 3) * 2);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..8) |j| {
                                const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const dl = if (j < 4) dl0 else dl1;
                                const ml = if (j < 4) ml0 else ml1;
                                for (0..4) |b| {
                                    const qv: i32 = @intCast(((qw >> @intCast(b * 8)) >> shift) & 3);
                                    dst[j * 4 + b] = dl * @as(f32, @floatFromInt(qv)) - ml;
                                }
                            }
                        }
                    },
                    .q3_k => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                            const b_idx: u5 = @intCast((ib & 1) * 16);
                            const s0: i8 = @bitCast(@as(u8, @intCast((sc_w >> b_idx) & 0xFF)));
                            const s1: i8 = @bitCast(@as(u8, @intCast((sc_w >> (b_idx + 8)) & 0xFF)));
                            const dl0 = d * @as(f32, @floatFromInt(s0));
                            const dl1 = d * @as(f32, @floatFromInt(s1));
                            const hc = ib >> 2;
                            const shift: u5 = @intCast((ib & 3) * 2);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..8) |j| {
                                const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                const hw = readU32Le(rep.aux_bytes[((blk_idx * aux_words + j) * 64 + r64) * 4 ..][0..4]);
                                const dl = if (j < 4) dl0 else dl1;
                                for (0..4) |b| {
                                    const sh: u5 = @intCast(b * 8);
                                    const lo2: i32 = @intCast(((qw >> sh) >> shift) & 3);
                                    const hbit: u32 = ((hw >> sh) >> @intCast(ib)) & 1;
                                    const qv: i32 = lo2 - (if (hbit != 0) @as(i32, 0) else @as(i32, 4));
                                    dst[j * 4 + b] = dl * @as(f32, @floatFromInt(qv));
                                }
                            }
                        }
                    },
                    .iq2_xxs => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const aux0 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                            const aux1 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                            const db = d * (0.5 + @as(f32, @floatFromInt(aux1 >> 28))) * 0.25;
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const g = IQ2XXS_GRID[(aux0 >> @intCast(l * 8)) & 0xFF];
                                const signs = KSIGNS_IQ2XS[(aux1 >> @intCast(7 * l)) & 127];
                                for (0..8) |j| {
                                    const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
                                    dst[l * 8 + j] = db * gv * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                }
                            }
                        }
                    },
                    .iq2_xs => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const sc_b: u8 = @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const db = [2]f32{
                                d * (0.5 + @as(f32, @floatFromInt(sc_b & 0xF))) * 0.25,
                                d * (0.5 + @as(f32, @floatFromInt(sc_b >> 4))) * 0.25,
                            };
                            const w0 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                            const w1 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const q16: u16 = @intCast(((if (l < 2) w0 else w1) >> @intCast((l & 1) * 16)) & 0xFFFF);
                                const g = IQ2XS_GRID[q16 & 511];
                                const signs = KSIGNS_IQ2XS[q16 >> 9];
                                const dl = db[l / 2];
                                for (0..8) |j| {
                                    const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
                                    dst[l * 8 + j] = dl * gv * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                }
                            }
                        }
                    },
                    .iq2_s => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const sc_b: u8 = @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const db = [2]f32{
                                d * (0.5 + @as(f32, @floatFromInt(sc_b & 0xF))) * 0.25,
                                d * (0.5 + @as(f32, @floatFromInt(sc_b >> 4))) * 0.25,
                            };
                            const q_idx_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                            const sgn_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                            const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const qh_b: u8 = @intCast((qh_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const idx: usize = ((q_idx_w >> @intCast(l * 8)) & 0xFF) | (@as(usize, (qh_b >> @intCast(2 * l)) & 3) << 8);
                                const signs: u8 = @intCast((sgn_w >> @intCast(l * 8)) & 0xFF);
                                const g = IQ2S_GRID[idx];
                                const dl = db[l / 2];
                                for (0..8) |j| {
                                    const gv: f32 = @floatFromInt((g >> @intCast(j * 8)) & 0xFF);
                                    dst[l * 8 + j] = dl * gv * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                }
                            }
                        }
                    },
                    .iq3_xxs => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const aux32 = readU32Le(rep.aux_bytes[((blk_idx * aux_words + ib) * 64 + r64) * 4 ..][0..4]);
                            const db = d * (0.5 + @as(f32, @floatFromInt(aux32 >> 28))) * 0.5;
                            const q0_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                            const q1_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const signs = KSIGNS_IQ2XS[(aux32 >> @intCast(7 * l)) & 127];
                                const qw = if (l < 2) q0_w else q1_w;
                                const sh: u5 = @intCast((l & 1) * 16);
                                const g1 = IQ3XXS_GRID[(qw >> sh) & 0xFF];
                                const g2 = IQ3XXS_GRID[(qw >> (sh + 8)) & 0xFF];
                                for (0..4) |j| {
                                    const v1: f32 = @floatFromInt((g1 >> @intCast(j * 8)) & 0xFF);
                                    const v2: f32 = @floatFromInt((g2 >> @intCast(j * 8)) & 0xFF);
                                    dst[l * 8 + j] = db * v1 * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                    dst[l * 8 + j + 4] = db * v2 * (if ((signs & KMASK_IQ2XS[j + 4]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                }
                            }
                        }
                    },
                    .iq3_s => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        const sc_w = readU32Le(rep.scales_bytes[(blk_idx * sc_words * 64 + r64) * 4 ..][0..4]);
                        for (0..8) |ib| {
                            const sc_n = (sc_w >> @intCast(ib * 4)) & 0xF;
                            const db = d * @as(f32, @floatFromInt(1 + 2 * sc_n));
                            const q0_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 3 + 0) * 64 + r64) * 4 ..][0..4]);
                            const q1_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 3 + 1) * 64 + r64) * 4 ..][0..4]);
                            const sgn_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 3 + 2) * 64 + r64) * 4 ..][0..4]);
                            const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const qh_b: u8 = @intCast((qh_w >> @intCast((ib & 3) * 8)) & 0xFF);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const signs: u8 = @intCast((sgn_w >> @intCast(l * 8)) & 0xFF);
                                const qw = if (l < 2) q0_w else q1_w;
                                const sh: u5 = @intCast((l & 1) * 16);
                                const idx1: usize = ((qw >> sh) & 0xFF) | (@as(usize, (qh_b >> @intCast(2 * l + 0)) & 1) << 8);
                                const idx2: usize = ((qw >> (sh + 8)) & 0xFF) | (@as(usize, (qh_b >> @intCast(2 * l + 1)) & 1) << 8);
                                const g1 = IQ3S_GRID[idx1];
                                const g2 = IQ3S_GRID[idx2];
                                for (0..4) |j| {
                                    const v1: f32 = @floatFromInt((g1 >> @intCast(j * 8)) & 0xFF);
                                    const v2: f32 = @floatFromInt((g2 >> @intCast(j * 8)) & 0xFF);
                                    dst[l * 8 + j] = db * v1 * (if ((signs & KMASK_IQ2XS[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                    dst[l * 8 + j + 4] = db * v2 * (if ((signs & KMASK_IQ2XS[j + 4]) != 0) @as(f32, -1.0) else @as(f32, 1.0));
                                }
                            }
                        }
                    },
                    .iq1_s => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                            const qh16: u16 = @intCast((qh_w >> @intCast((ib & 1) * 16)) & 0xFFFF);
                            const dl = d * @as(f32, @floatFromInt(2 * ((qh16 >> 12) & 7) + 1));
                            const delta: f32 = if ((qh16 & 0x8000) != 0) -IQ1S_DELTA else IQ1S_DELTA;
                            const qs_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib) * 64 + r64) * 4 ..][0..4]);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const idx: usize = ((qs_w >> @intCast(l * 8)) & 0xFF) | (@as(usize, (qh16 >> @intCast(3 * l)) & 7) << 8);
                                const g = IQ1S_GRID[idx];
                                for (0..8) |j| {
                                    const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
                                    dst[l * 8 + j] = dl * (@as(f32, @floatFromInt(gv)) + delta);
                                }
                            }
                        }
                    },
                    .iq1_m => {
                        const d = f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]));
                        for (0..8) |ib| {
                            const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                            const sc16: u16 = @intCast((sc_w >> @intCast(((ib >> 1) & 1) * 16)) & 0xFFFF);
                            const sh_sc: u4 = @intCast((ib & 1) * 6);
                            const dl1 = d * @as(f32, @floatFromInt(2 * ((sc16 >> sh_sc) & 7) + 1));
                            const dl2 = d * @as(f32, @floatFromInt(2 * ((sc16 >> (sh_sc + 3)) & 7) + 1));
                            const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                            const qh16: u16 = @intCast((qh_w >> @intCast((ib & 1) * 16)) & 0xFFFF);
                            const qs_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib) * 64 + r64) * 4 ..][0..4]);
                            const dst = out_row[kb * 256 + ib * 32 ..][0..32];
                            for (0..4) |l| {
                                const qh_nib: u16 = (qh16 >> @intCast(l * 4)) & 0xF;
                                const idx: usize = ((qs_w >> @intCast(l * 8)) & 0xFF) | (@as(usize, qh_nib & 7) << 8);
                                const delta: f32 = if ((qh_nib & 8) != 0) -IQ1S_DELTA else IQ1S_DELTA;
                                const g = IQ1S_GRID[idx];
                                const dl = if (l < 2) dl1 else dl2;
                                for (0..8) |j| {
                                    const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
                                    dst[l * 8 + j] = dl * (@as(f32, @floatFromInt(gv)) + delta);
                                }
                            }
                        }
                    },
                    .mxfp4 => {
                        const d = e8m0ToF32Half(@intCast(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]) & 0xFF));
                        const dst = out_row[kb * 32 ..][0..32];
                        for (0..4) |w| {
                            const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + w) * 64 + r64) * 4 ..][0..4]);
                            for (0..4) |b| {
                                const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                dst[w * 4 + b] = @as(f32, @floatFromInt(KVALUES_MXFP4[byte & 0xF])) * d;
                                dst[16 + w * 4 + b] = @as(f32, @floatFromInt(KVALUES_MXFP4[byte >> 4])) * d;
                            }
                        }
                    },
                }
            }
        }
    }
}

pub const BlobEntry = struct {
    kind: u32,
    flags: u32,
    r_total: u32,
    k_cols: u32,
    qs_off: u64,
    qs_len: u64,
    d_off: u64,
    d_len: u64,
    scales_off: u64,
    scales_len: u64,
    aux_off: u64,
    aux_len: u64,
};

const BLOB_HEADER_BYTES: usize = 16;
const BLOB_ENTRY_BYTES: usize = 80;

fn alignUp64(v: usize) usize {
    return (v + 63) & ~@as(usize, 63);
}

/// Serializes 1 (dense) or E (MoE experts) repacked slices into one 64B-aligned `GGMLBLB1` blob.
pub fn buildGgmlBlob(allocator: std.mem.Allocator, slices: []const RepackedGgmlSlice) ![]u8 {
    if (slices.len == 0) return error.EmptyBlob;
    const table_end = alignUp64(BLOB_HEADER_BYTES + slices.len * BLOB_ENTRY_BYTES);
    var total_bytes: usize = table_end;
    for (slices) |sl| {
        total_bytes += alignUp64(sl.qs_bytes.len);
        total_bytes += alignUp64(sl.d_bytes.len);
        total_bytes += alignUp64(sl.scales_bytes.len);
        total_bytes += alignUp64(sl.aux_bytes.len);
    }

    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);
    @memset(out, 0);

    @memcpy(out[0..8], &GGML_BLOB_MAGIC);
    writeU32Le(out[8..12], @intCast(slices.len));
    writeU32Le(out[12..16], 0);

    var cursor: usize = table_end;
    for (slices, 0..) |sl, i| {
        const eo = BLOB_HEADER_BYTES + i * BLOB_ENTRY_BYTES;
        writeU32Le(out[eo + 0 ..][0..4], @intFromEnum(sl.kind));
        writeU32Le(out[eo + 4 ..][0..4], sl.flags);
        writeU32Le(out[eo + 8 ..][0..4], sl.r_total);
        writeU32Le(out[eo + 12 ..][0..4], sl.k_cols);

        const qs_off = cursor;
        if (sl.qs_bytes.len > 0) @memcpy(out[cursor..][0..sl.qs_bytes.len], sl.qs_bytes);
        cursor += alignUp64(sl.qs_bytes.len);

        const d_off = cursor;
        if (sl.d_bytes.len > 0) @memcpy(out[cursor..][0..sl.d_bytes.len], sl.d_bytes);
        cursor += alignUp64(sl.d_bytes.len);

        const scales_off = if (sl.scales_bytes.len > 0) cursor else 0;
        if (sl.scales_bytes.len > 0) @memcpy(out[cursor..][0..sl.scales_bytes.len], sl.scales_bytes);
        cursor += alignUp64(sl.scales_bytes.len);

        const aux_off = if (sl.aux_bytes.len > 0) cursor else 0;
        if (sl.aux_bytes.len > 0) @memcpy(out[cursor..][0..sl.aux_bytes.len], sl.aux_bytes);
        cursor += alignUp64(sl.aux_bytes.len);

        std.mem.writeInt(u64, out[eo + 16 ..][0..8], qs_off, .little);
        std.mem.writeInt(u64, out[eo + 24 ..][0..8], sl.qs_bytes.len, .little);
        std.mem.writeInt(u64, out[eo + 32 ..][0..8], d_off, .little);
        std.mem.writeInt(u64, out[eo + 40 ..][0..8], sl.d_bytes.len, .little);
        std.mem.writeInt(u64, out[eo + 48 ..][0..8], scales_off, .little);
        std.mem.writeInt(u64, out[eo + 56 ..][0..8], sl.scales_bytes.len, .little);
        std.mem.writeInt(u64, out[eo + 64 ..][0..8], aux_off, .little);
        std.mem.writeInt(u64, out[eo + 72 ..][0..8], sl.aux_bytes.len, .little);
    }
    return out;
}

pub fn parseGgmlBlobNumDescs(blob: []const u8) !u32 {
    if (blob.len < BLOB_HEADER_BYTES) return error.TruncatedGgmlBlob;
    if (!std.mem.eql(u8, blob[0..8], &GGML_BLOB_MAGIC)) return error.InvalidGgmlBlobMagic;
    const n = readU32Le(blob[8..12]);
    if (n == 0 or blob.len < BLOB_HEADER_BYTES + @as(usize, n) * BLOB_ENTRY_BYTES) {
        return error.TruncatedGgmlBlob;
    }
    return n;
}

pub fn fillGgmlDescsFromBlob(blob: []const u8, base_va: u64, out_descs: []abi.Hix2GgmlDesc) !u32 {
    const n = try parseGgmlBlobNumDescs(blob);
    if (out_descs.len < n) return error.OutputTooSmall;
    for (0..n) |i| {
        const eo = BLOB_HEADER_BYTES + i * BLOB_ENTRY_BYTES;
        const kind = readU32Le(blob[eo + 0 ..][0..4]);
        const flags = readU32Le(blob[eo + 4 ..][0..4]);
        const r_total = readU32Le(blob[eo + 8 ..][0..4]);
        const k_cols = readU32Le(blob[eo + 12 ..][0..4]);
        const qs_off = std.mem.readInt(u64, blob[eo + 16 ..][0..8], .little);
        const qs_len = std.mem.readInt(u64, blob[eo + 24 ..][0..8], .little);
        const d_off = std.mem.readInt(u64, blob[eo + 32 ..][0..8], .little);
        const d_len = std.mem.readInt(u64, blob[eo + 40 ..][0..8], .little);
        const sc_off = std.mem.readInt(u64, blob[eo + 48 ..][0..8], .little);
        const sc_len = std.mem.readInt(u64, blob[eo + 56 ..][0..8], .little);
        const aux_off = std.mem.readInt(u64, blob[eo + 64 ..][0..8], .little);
        const aux_len = std.mem.readInt(u64, blob[eo + 72 ..][0..8], .little);

        if (qs_off + qs_len > blob.len or d_off + d_len > blob.len or
            sc_off + sc_len > blob.len or aux_off + aux_len > blob.len)
        {
            return error.TruncatedGgmlBlob;
        }
        out_descs[i] = .{
            .qs_va = base_va + qs_off,
            .d_va = base_va + d_off,
            .scales_va = if (sc_len > 0) base_va + sc_off else 0,
            .aux_va = if (aux_len > 0) base_va + aux_off else 0,
            .r_total = r_total,
            .k_cols = k_cols,
            .kind = kind,
            .flags = flags,
            .pad = .{ 0, 0, 0, 0 },
        };
    }
    return n;
}

/// CPU activation per-32 symmetric int8 quantization oracle matching `hix2_ggml_quant_a8`.
/// `out_sum` stores packed `(int16_t sum_lo16, int16_t sum_hi16)` per 32-element sub-block.
pub fn quantizeActPer32Cpu(
    x_f16: []const u16,
    m_tokens: u32,
    k_cols: u32,
    out_i8: []i8,
    out_sc: []f32,
    out_sum: []u32,
) !void {
    if ((k_cols % 32) != 0) return error.UnalignedKCols;
    const n_k32 = k_cols / 32;
    if (x_f16.len != @as(usize, m_tokens) * k_cols or
        out_i8.len != @as(usize, m_tokens) * k_cols or
        out_sc.len != @as(usize, m_tokens) * n_k32 or
        out_sum.len != @as(usize, m_tokens) * n_k32)
    {
        return error.BufferSizeMismatch;
    }

    for (0..m_tokens) |m| {
        for (0..n_k32) |sb| {
            const base = m * k_cols + sb * 32;
            var amax: f32 = 0.0;
            var vals: [32]f32 = undefined;
            for (0..32) |j| {
                const v = f16BitsToF32(x_f16[base + j]);
                vals[j] = v;
                amax = @max(amax, @abs(v));
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            var qsum_lo: i32 = 0;
            var qsum_hi: i32 = 0;
            for (0..32) |j| {
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(vals[j] * inv))), -127, 127);
                out_i8[base + j] = @intCast(qi);
                if (j < 16) qsum_lo += qi else qsum_hi += qi;
            }
            const lo16: u16 = @bitCast(@as(i16, @intCast(qsum_lo)));
            const hi16: u16 = @bitCast(@as(i16, @intCast(qsum_hi)));
            out_sc[m * n_k32 + sb] = sc;
            out_sum[m * n_k32 + sb] = @as(u32, lo16) | (@as(u32, hi16) << 16);
        }
    }
}

/// FP64 reference oracle matching `hix2_ggml_*_gemv_a8` / `gemm_a8` W * X_a8 dot products.
pub fn refGemmA8F64(
    rep: *const RepackedGgmlSlice,
    x_i8: []const i8,
    x_sc: []const f32,
    x_sum: []const u32,
    m_tokens: u32,
    out_f32: []f32,
) !void {
    const r_total = rep.r_total;
    const k_cols = rep.k_cols;
    const n_k32 = k_cols / 32;
    if (out_f32.len != @as(usize, m_tokens) * r_total) return error.InvalidOutputSize;

    const bk = rep.kind.blkElems();
    const rg_cnt: usize = @intCast(r_total / ROW_GROUP);
    const n_kb: usize = @intCast(k_cols / bk);
    const sb_per_blk: usize = @intCast(bk / 32);
    const qs_words = rep.kind.qsWordsPerBlk();
    const sc_words = rep.kind.scalesWordsPerBlk();
    const aux_words = rep.kind.auxWordsPerBlk();

    for (0..m_tokens) |m| {
        const xm_i8 = x_i8[m * k_cols ..][0..k_cols];
        const xm_sc = x_sc[m * n_k32 ..][0..n_k32];
        const xm_sum = x_sum[m * n_k32 ..][0..n_k32];
        for (0..rg_cnt) |rg| {
            for (0..ROW_GROUP) |r64| {
                const row = rg * ROW_GROUP + r64;
                var acc: f64 = 0.0;
                for (0..n_kb) |kb| {
                    const blk_idx = rg * n_kb + kb;
                    for (0..sb_per_blk) |ib| {
                        const k32 = kb * sb_per_blk + ib;
                        const xsc_f: f64 = @floatCast(xm_sc[k32]);
                        const xsum_p = xm_sum[k32];
                        const s_lo_f: f64 = @floatFromInt(@as(i16, @bitCast(@as(u16, @truncate(xsum_p)))));
                        const s_hi_f: f64 = @floatFromInt(@as(i16, @bitCast(@as(u16, @truncate(xsum_p >> 16)))));
                        switch (rep.kind) {
                            .iq4_nl, .iq4_xs => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                var dl = d;
                                if (rep.kind == .iq4_xs) {
                                    const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                    const s8: i8 = @bitCast(@as(u8, @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF)));
                                    dl *= @floatFromInt(s8);
                                }
                                var dot: i32 = 0;
                                for (0..4) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 4 + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                        dot += @as(i32, KVALUES_IQ4NL[byte & 0xF]) * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        dot += @as(i32, KVALUES_IQ4NL[byte >> 4]) * @as(i32, xm_i8[k32 * 32 + 16 + j * 4 + b]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (dl * xsc_f);
                            },
                            .mxfp4 => {
                                const d: f64 = @floatCast(e8m0ToF32Half(@intCast(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2]) & 0xFF)));
                                var dot: i32 = 0;
                                for (0..4) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const byte: u8 = @intCast((qw >> @intCast(b * 8)) & 0xFF);
                                        dot += @as(i32, KVALUES_MXFP4[byte & 0xF]) * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        dot += @as(i32, KVALUES_MXFP4[byte >> 4]) * @as(i32, xm_i8[k32 * 32 + 16 + j * 4 + b]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (d * xsc_f);
                            },
                            .q8_0 => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                var dot: i32 = 0;
                                for (0..8) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const qv: i8 = @bitCast(@as(u8, @intCast((qw >> @intCast(b * 8)) & 0xFF)));
                                        dot += @as(i32, qv) * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (d * xsc_f);
                            },
                            .q4_k, .q5_k => {
                                const dm_w = readU32Le(rep.d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4]);
                                const d: f64 = @floatCast(f16BitsToF32(@intCast(dm_w & 0xFFFF)));
                                const dmin: f64 = @floatCast(f16BitsToF32(@intCast(dm_w >> 16)));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const mn_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + 2 + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const sc: f64 = @floatFromInt((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                const mn: f64 = @floatFromInt((mn_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                const chunk = ib >> 1;
                                const nib_shift: u5 = if ((ib & 1) != 0) 4 else 0;
                                const is_q5 = (rep.kind == .q5_k);
                                var dot: i32 = 0;
                                for (0..8) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + chunk * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    const hw = if (is_q5) readU32Le(rep.aux_bytes[((blk_idx * aux_words + j) * 64 + r64) * 4 ..][0..4]) else 0;
                                    for (0..4) |b| {
                                        const s: u5 = @intCast(b * 8);
                                        var q: i32 = @intCast(((qw >> s) >> nib_shift) & 0xF);
                                        if (is_q5 and (((hw >> s) >> @intCast(ib)) & 1) != 0) q += 16;
                                        dot += q * @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(dot)) * (d * sc) - (dmin * mn) * (s_lo_f + s_hi_f)) * xsc_f;
                            },
                            .q6_k => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const hc = ib >> 2;
                                const q_hi_nib = (ib >> 1) & 1;
                                const p = ib & 1;
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + hc * 2 + q_hi_nib) * 64 + r64) * 4 ..][0..4]);
                                const sc0: f64 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 0) * 8)) & 0xFF)))));
                                const sc1: f64 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> @intCast((p * 2 + 1) * 8)) & 0xFF)))));
                                const nib_shift: u5 = if (q_hi_nib != 0) 4 else 0;
                                const hbit_idx: u5 = @intCast((ib & 3) * 2);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..8) |j| {
                                    const ql = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 16 + p * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    const qh = readU32Le(rep.aux_bytes[((blk_idx * aux_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const s: u5 = @intCast(b * 8);
                                        const lo4: u32 = ((ql >> s) >> nib_shift) & 0xF;
                                        const hi2: u32 = (((qh >> s) >> hbit_idx) & 3) << 4;
                                        const q: i32 = @as(i32, @intCast(lo4 | hi2)) - 32;
                                        const xv = @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        if (j < 4) d0 += q * xv else d1 += q * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * (d * sc0) + @as(f64, @floatFromInt(d1)) * (d * sc1)) * xsc_f;
                            },
                            .q2_k => {
                                const dm_w = readU32Le(rep.d_bytes[(blk_idx * 64 + r64) * 4 ..][0..4]);
                                const d: f64 = @floatCast(f16BitsToF32(@intCast(dm_w & 0xFFFF)));
                                const dmin: f64 = @floatCast(f16BitsToF32(@intCast(dm_w >> 16)));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                                const pair_sh: u5 = @intCast((ib & 1) * 16);
                                const b0: u8 = @intCast((sc_w >> pair_sh) & 0xFF);
                                const b1: u8 = @intCast((sc_w >> (pair_sh + 8)) & 0xFF);
                                const dl0 = d * @as(f64, @floatFromInt(b0 & 0xF));
                                const ml0 = dmin * @as(f64, @floatFromInt(b0 >> 4));
                                const dl1 = d * @as(f64, @floatFromInt(b1 & 0xF));
                                const ml1 = dmin * @as(f64, @floatFromInt(b1 >> 4));
                                const hc = ib >> 2;
                                const shift: u5 = @intCast((ib & 3) * 2);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..8) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const qv: i32 = @intCast(((qw >> @intCast(b * 8)) >> shift) & 3);
                                        const xv = @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        if (j < 4) d0 += qv * xv else d1 += qv * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * dl0 + @as(f64, @floatFromInt(d1)) * dl1 - ml0 * s_lo_f - ml1 * s_hi_f) * xsc_f;
                            },
                            .q3_k => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                                const b_idx: u5 = @intCast((ib & 1) * 16);
                                const s0: f64 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> b_idx) & 0xFF)))));
                                const s1: f64 = @floatFromInt(@as(i8, @bitCast(@as(u8, @intCast((sc_w >> (b_idx + 8)) & 0xFF)))));
                                const hc = ib >> 2;
                                const shift: u5 = @intCast((ib & 3) * 2);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..8) |j| {
                                    const qw = readU32Le(rep.qs_bytes[((blk_idx * qs_words + hc * 8 + j) * 64 + r64) * 4 ..][0..4]);
                                    const hw = readU32Le(rep.aux_bytes[((blk_idx * aux_words + j) * 64 + r64) * 4 ..][0..4]);
                                    for (0..4) |b| {
                                        const sh: u5 = @intCast(b * 8);
                                        const lo2: i32 = @intCast(((qw >> sh) >> shift) & 3);
                                        const hbit: u32 = ((hw >> sh) >> @intCast(ib)) & 1;
                                        const qv: i32 = lo2 - (if (hbit != 0) @as(i32, 0) else @as(i32, 4));
                                        const xv = @as(i32, xm_i8[k32 * 32 + j * 4 + b]);
                                        if (j < 4) d0 += qv * xv else d1 += qv * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * (d * s0) + @as(f64, @floatFromInt(d1)) * (d * s1)) * xsc_f;
                            },
                            .iq2_xxs => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const aux0 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                                const aux1 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                                const db: f64 = d * (0.5 + @as(f64, @floatFromInt(aux1 >> 28))) * 0.25;
                                var dot: i32 = 0;
                                for (0..4) |l| {
                                    const g = IQ2XXS_GRID[(aux0 >> @intCast(l * 8)) & 0xFF];
                                    const signs = KSIGNS_IQ2XS[(aux1 >> @intCast(7 * l)) & 127];
                                    for (0..8) |j| {
                                        const gv: i32 = @intCast((g >> @intCast(j * 8)) & 0xFF);
                                        const sv: i32 = if ((signs & KMASK_IQ2XS[j]) != 0) -gv else gv;
                                        dot += sv * @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (db * xsc_f);
                            },
                            .iq2_xs => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const sc_b: u8 = @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                const db0: f64 = d * (0.5 + @as(f64, @floatFromInt(sc_b & 0xF))) * 0.25;
                                const db1: f64 = d * (0.5 + @as(f64, @floatFromInt(sc_b >> 4))) * 0.25;
                                const w0 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                                const w1 = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..4) |l| {
                                    const q16: u16 = @intCast(((if (l < 2) w0 else w1) >> @intCast((l & 1) * 16)) & 0xFFFF);
                                    const g = IQ2XS_GRID[q16 & 511];
                                    const signs = KSIGNS_IQ2XS[q16 >> 9];
                                    for (0..8) |j| {
                                        const gv: i32 = @intCast((g >> @intCast(j * 8)) & 0xFF);
                                        const sv: i32 = if ((signs & KMASK_IQ2XS[j]) != 0) -gv else gv;
                                        const xv = @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                        if (l < 2) d0 += sv * xv else d1 += sv * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * db0 + @as(f64, @floatFromInt(d1)) * db1) * xsc_f;
                            },
                            .iq2_s => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const sc_b: u8 = @intCast((sc_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                const db0: f64 = d * (0.5 + @as(f64, @floatFromInt(sc_b & 0xF))) * 0.25;
                                const db1: f64 = d * (0.5 + @as(f64, @floatFromInt(sc_b >> 4))) * 0.25;
                                const q_idx_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                                const sgn_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                                const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const qh_b: u8 = @intCast((qh_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..4) |l| {
                                    const idx: usize = ((q_idx_w >> @intCast(l * 8)) & 0xFF) | (@as(usize, (qh_b >> @intCast(2 * l)) & 3) << 8);
                                    const signs: u8 = @intCast((sgn_w >> @intCast(l * 8)) & 0xFF);
                                    const g = IQ2S_GRID[idx];
                                    for (0..8) |j| {
                                        const gv: i32 = @intCast((g >> @intCast(j * 8)) & 0xFF);
                                        const sv: i32 = if ((signs & KMASK_IQ2XS[j]) != 0) -gv else gv;
                                        const xv = @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                        if (l < 2) d0 += sv * xv else d1 += sv * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * db0 + @as(f64, @floatFromInt(d1)) * db1) * xsc_f;
                            },
                            .iq3_xxs => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const aux32 = readU32Le(rep.aux_bytes[((blk_idx * aux_words + ib) * 64 + r64) * 4 ..][0..4]);
                                const db: f64 = d * (0.5 + @as(f64, @floatFromInt(aux32 >> 28))) * 0.5;
                                const q0_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 0) * 64 + r64) * 4 ..][0..4]);
                                const q1_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 2 + 1) * 64 + r64) * 4 ..][0..4]);
                                var dot: i32 = 0;
                                for (0..4) |l| {
                                    const signs = KSIGNS_IQ2XS[(aux32 >> @intCast(7 * l)) & 127];
                                    const qw = if (l < 2) q0_w else q1_w;
                                    const sh: u5 = @intCast((l & 1) * 16);
                                    const g1 = IQ3XXS_GRID[(qw >> sh) & 0xFF];
                                    const g2 = IQ3XXS_GRID[(qw >> (sh + 8)) & 0xFF];
                                    for (0..4) |j| {
                                        const v1: i32 = @intCast((g1 >> @intCast(j * 8)) & 0xFF);
                                        const v2: i32 = @intCast((g2 >> @intCast(j * 8)) & 0xFF);
                                        const s1: i32 = if ((signs & KMASK_IQ2XS[j]) != 0) -v1 else v1;
                                        const s2: i32 = if ((signs & KMASK_IQ2XS[j + 4]) != 0) -v2 else v2;
                                        dot += s1 * @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                        dot += s2 * @as(i32, xm_i8[k32 * 32 + l * 8 + j + 4]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (db * xsc_f);
                            },
                            .iq3_s => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const sc_w = readU32Le(rep.scales_bytes[(blk_idx * sc_words * 64 + r64) * 4 ..][0..4]);
                                const db: f64 = d * @as(f64, @floatFromInt(1 + 2 * ((sc_w >> @intCast(ib * 4)) & 0xF)));
                                const q0_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 3 + 0) * 64 + r64) * 4 ..][0..4]);
                                const q1_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 3 + 1) * 64 + r64) * 4 ..][0..4]);
                                const sgn_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib * 3 + 2) * 64 + r64) * 4 ..][0..4]);
                                const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const qh_b: u8 = @intCast((qh_w >> @intCast((ib & 3) * 8)) & 0xFF);
                                var dot: i32 = 0;
                                for (0..4) |l| {
                                    const signs: u8 = @intCast((sgn_w >> @intCast(l * 8)) & 0xFF);
                                    const qw = if (l < 2) q0_w else q1_w;
                                    const sh: u5 = @intCast((l & 1) * 16);
                                    const idx1: usize = ((qw >> sh) & 0xFF) | (@as(usize, (qh_b >> @intCast(2 * l + 0)) & 1) << 8);
                                    const idx2: usize = ((qw >> (sh + 8)) & 0xFF) | (@as(usize, (qh_b >> @intCast(2 * l + 1)) & 1) << 8);
                                    const g1 = IQ3S_GRID[idx1];
                                    const g2 = IQ3S_GRID[idx2];
                                    for (0..4) |j| {
                                        const v1: i32 = @intCast((g1 >> @intCast(j * 8)) & 0xFF);
                                        const v2: i32 = @intCast((g2 >> @intCast(j * 8)) & 0xFF);
                                        const s1: i32 = if ((signs & KMASK_IQ2XS[j]) != 0) -v1 else v1;
                                        const s2: i32 = if ((signs & KMASK_IQ2XS[j + 4]) != 0) -v2 else v2;
                                        dot += s1 * @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                        dot += s2 * @as(i32, xm_i8[k32 * 32 + l * 8 + j + 4]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (db * xsc_f);
                            },
                            .iq1_s => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                                const qh16: u16 = @intCast((qh_w >> @intCast((ib & 1) * 16)) & 0xFFFF);
                                const dl: f64 = d * @as(f64, @floatFromInt(2 * ((qh16 >> 12) & 7) + 1)) * 0.125;
                                const d_sgn: i32 = if ((qh16 & 0x8000) != 0) -1 else 1;
                                const qs_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib) * 64 + r64) * 4 ..][0..4]);
                                var dot: i32 = 0;
                                for (0..4) |l| {
                                    const idx: usize = ((qs_w >> @intCast(l * 8)) & 0xFF) | (@as(usize, (qh16 >> @intCast(3 * l)) & 7) << 8);
                                    const g = IQ1S_GRID[idx];
                                    for (0..8) |j| {
                                        const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
                                        const qv: i32 = @as(i32, gv) * 8 + d_sgn;
                                        dot += qv * @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                    }
                                }
                                acc += @as(f64, @floatFromInt(dot)) * (dl * xsc_f);
                            },
                            .iq1_m => {
                                const d: f64 = @floatCast(f16BitsToF32(readU16Le(rep.d_bytes[(blk_idx * 64 + r64) * 2 ..][0..2])));
                                const sc_w = readU32Le(rep.scales_bytes[((blk_idx * sc_words + (ib >> 2)) * 64 + r64) * 4 ..][0..4]);
                                const sc16: u16 = @intCast((sc_w >> @intCast(((ib >> 1) & 1) * 16)) & 0xFFFF);
                                const sh_sc: u4 = @intCast((ib & 1) * 6);
                                const dl1: f64 = d * @as(f64, @floatFromInt(2 * ((sc16 >> sh_sc) & 7) + 1)) * 0.125;
                                const dl2: f64 = d * @as(f64, @floatFromInt(2 * ((sc16 >> (sh_sc + 3)) & 7) + 1)) * 0.125;
                                const qh_w = readU32Le(rep.aux_bytes[((blk_idx * aux_words + (ib >> 1)) * 64 + r64) * 4 ..][0..4]);
                                const qh16: u16 = @intCast((qh_w >> @intCast((ib & 1) * 16)) & 0xFFFF);
                                const qs_w = readU32Le(rep.qs_bytes[((blk_idx * qs_words + ib) * 64 + r64) * 4 ..][0..4]);
                                var d0: i32 = 0;
                                var d1: i32 = 0;
                                for (0..4) |l| {
                                    const qh_nib: u16 = (qh16 >> @intCast(l * 4)) & 0xF;
                                    const idx: usize = ((qs_w >> @intCast(l * 8)) & 0xFF) | (@as(usize, qh_nib & 7) << 8);
                                    const d_sgn: i32 = if ((qh_nib & 8) != 0) -1 else 1;
                                    const g = IQ1S_GRID[idx];
                                    for (0..8) |j| {
                                        const gv: i8 = @bitCast(@as(u8, @intCast((g >> @intCast(j * 8)) & 0xFF)));
                                        const qv: i32 = @as(i32, gv) * 8 + d_sgn;
                                        const xv = @as(i32, xm_i8[k32 * 32 + l * 8 + j]);
                                        if (l < 2) d0 += qv * xv else d1 += qv * xv;
                                    }
                                }
                                acc += (@as(f64, @floatFromInt(d0)) * dl1 + @as(f64, @floatFromInt(d1)) * dl2) * xsc_f;
                            },
                        }
                    }
                }
                out_f32[m * r_total + row] = @floatCast(acc);
            }
        }
    }
}

/// FP64 exact reference `Y[m, r] = sum_k dequant(W[r, k]) * f16(X[m, k])`.
pub fn refGemmExactF64(
    allocator: std.mem.Allocator,
    kind: GgmlKind,
    raw: []const u8,
    r_logical: u32,
    k_cols: u32,
    x_f16: []const u16,
    m_tokens: u32,
    out_f32: []f32,
) !void {
    if (out_f32.len < @as(usize, m_tokens) * r_logical) return error.InvalidOutputSize;
    const row_bytes = try kind.rowRawBytes(k_cols);
    const w_row = try allocator.alloc(f32, k_cols);
    defer allocator.free(w_row);

    for (0..r_logical) |r| {
        try dequantRow(kind, raw[r * row_bytes ..][0..row_bytes], w_row);
        for (0..m_tokens) |m| {
            const x_row = x_f16[m * k_cols ..][0..k_cols];
            var acc: f64 = 0.0;
            for (0..k_cols) |k| {
                acc += @as(f64, @floatCast(w_row[k])) * @as(f64, @floatCast(f16BitsToF32(x_row[k])));
            }
            out_f32[m * r_logical + r] = @floatCast(acc);
        }
    }
}

test "all 16 ggml formats: canonical decode, K-first repack 0-ULP roundtrip, GGUF bridge, and GGMLBLB1" {
    const allocator = std.testing.allocator;
    const kinds = ALL_KINDS;
    const r: u32 = 77;
    const k: u32 = 512;

    // Verify ksigns_iq2xs parity invariant and iq1s_grid_gpu <-> iq1s_grid bit-exact bijection.
    for (KSIGNS_IQ2XS, 0..) |sg, idx| {
        const expected: u8 = @intCast(idx | ((@as(usize, @popCount(@as(u8, @intCast(idx)))) & 1) << 7));
        try std.testing.expectEqual(expected, sg);
    }
    for (IQ1S_GRID, IQ1S_GRID_GPU) |g64, g32| {
        for (0..4) |j| {
            const v0: i8 = @bitCast(@as(u8, @intCast((g64 >> @intCast(j * 8)) & 0xFF)));
            const v1: i8 = @bitCast(@as(u8, @intCast((g64 >> @intCast((j + 4) * 8)) & 0xFF)));
            const ug0: i32 = @as(i32, @intCast((g32 >> @intCast(j * 8)) & 3)) - 1;
            const ug1: i32 = @as(i32, @intCast((g32 >> @intCast(j * 8 + 4)) & 3)) - 1;
            try std.testing.expectEqual(@as(i32, v0), ug0);
            try std.testing.expectEqual(@as(i32, v1), ug1);
        }
    }

    const src_f32 = try allocator.alloc(f32, r * k);
    defer allocator.free(src_f32);
    for (src_f32, 0..) |*dst, idx| {
        const x = @as(f32, @floatFromInt(@as(i32, @intCast(idx % 97)) - 48)) * 0.03125;
        dst.* = x + @as(f32, if ((idx & 7) == 0) 0.15 else -0.05);
    }

    const w_ref = try allocator.alloc(f32, r * k);
    defer allocator.free(w_ref);

    // Prepare activations for refGemmA8F64 vs refGemmExactF64 parity check across all 16 formats.
    const m_tok: u32 = 2;
    const x_f16 = try allocator.alloc(u16, m_tok * k);
    defer allocator.free(x_f16);
    for (x_f16, 0..) |*dst, idx| {
        const v = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13) % 61)) - 30)) * 0.05;
        dst.* = f32ToF16Bits(v);
    }
    const x_i8 = try allocator.alloc(i8, m_tok * k);
    defer allocator.free(x_i8);
    const x_sc = try allocator.alloc(f32, m_tok * (k / 32));
    defer allocator.free(x_sc);
    const x_sum = try allocator.alloc(u32, m_tok * (k / 32));
    defer allocator.free(x_sum);
    try quantizeActPer32Cpu(x_f16, m_tok, k, x_i8, x_sc, x_sum);

    var rep_list: [kinds.len]RepackedGgmlSlice = undefined;
    var n_built: usize = 0;
    defer for (0..n_built) |i| rep_list[i].deinit(allocator);

    for (kinds, 0..) |kind, ki| {
        const rb = try kind.rowRawBytes(k);
        const raw = try allocator.alloc(u8, r * rb);
        defer allocator.free(raw);
        for (0..r) |row| {
            try quantizeRow(kind, src_f32[row * k ..][0..k], raw[row * rb ..][0..rb]);
            try dequantRow(kind, raw[row * rb ..][0..rb], w_ref[row * k ..][0..k]);
        }

        var rep = try repack(allocator, kind, raw, r, k);
        rep_list[ki] = rep;
        n_built += 1;
        try std.testing.expectEqual(@as(u32, 128), rep.r_total);

        const w_dec = try allocator.alloc(f32, rep.r_total * k);
        defer allocator.free(w_dec);
        try dequantRepackedToF32(&rep, w_dec);

        for (0..r) |row| {
            for (0..k) |col| {
                try std.testing.expectEqual(w_ref[row * k + col], w_dec[row * k + col]);
            }
        }
        // Padding rows [r .. 128) decode to exact zero
        for (r..rep.r_total) |row| {
            for (0..k) |col| {
                try std.testing.expectEqual(@as(f32, 0.0), w_dec[row * k + col]);
            }
        }

        // Check K-slice [col 256..512)
        var rep_k2 = try repackSlice(allocator, kind, raw, 0, r, k, 256, 256);
        defer rep_k2.deinit(allocator);
        const w_k2 = try allocator.alloc(f32, rep_k2.r_total * 256);
        defer allocator.free(w_k2);
        try dequantRepackedToF32(&rep_k2, w_k2);
        for (0..r) |row| {
            for (0..256) |col| {
                try std.testing.expectEqual(w_ref[row * k + 256 + col], w_k2[row * 256 + col]);
            }
        }

        // Verify A8 GEMM oracle matches exact F64 matmul tightly (high cosine / low rel err)
        const y_exact = try allocator.alloc(f32, m_tok * r);
        defer allocator.free(y_exact);
        const y_a8 = try allocator.alloc(f32, m_tok * rep.r_total);
        defer allocator.free(y_a8);
        try refGemmExactF64(allocator, kind, raw, r, k, x_f16, m_tok, y_exact);
        try refGemmA8F64(&rep, x_i8, x_sc, x_sum, m_tok, y_a8);
        var sum_sq_err: f64 = 0.0;
        var sum_sq_ref: f64 = 0.0;
        for (0..m_tok) |m| {
            for (0..r) |row| {
                const e = @as(f64, y_a8[m * rep.r_total + row]) - @as(f64, y_exact[m * r + row]);
                const v = @as(f64, y_exact[m * r + row]);
                sum_sq_err += e * e;
                sum_sq_ref += v * v;
            }
        }
        try std.testing.expect(sum_sq_ref > 0.0);
        try std.testing.expect(@sqrt(sum_sq_err / sum_sq_ref) < 0.02);
    }

    // Check GGMLBLB1 serialization + Hix2GgmlDesc hydration
    const blob = try buildGgmlBlob(allocator, rep_list[0..kinds.len]);
    defer allocator.free(blob);
    try std.testing.expectEqual(@as(u32, kinds.len), try parseGgmlBlobNumDescs(blob));
    var descs: [kinds.len]abi.Hix2GgmlDesc = undefined;
    const base_va: u64 = 0x1000_0000;
    const filled = try fillGgmlDescsFromBlob(blob, base_va, &descs);
    try std.testing.expectEqual(@as(u32, kinds.len), filled);
    for (kinds, 0..) |kind, i| {
        try std.testing.expectEqual(@intFromEnum(kind), descs[i].kind);
        try std.testing.expectEqual(@as(u32, 128), descs[i].r_total);
        try std.testing.expectEqual(k, descs[i].k_cols);
        try std.testing.expect((descs[i].qs_va & 63) == 0);
        try std.testing.expect((descs[i].d_va & 63) == 0);
    }

    // Check GGUF bridge on synthetic multi-tensor GGUF
    var q4_raw: [Q4_K_BLOCK_BYTES * 2]u8 = undefined;
    try quantizeRowQ4K(src_f32[0..256], q4_raw[0..Q4_K_BLOCK_BYTES]);
    try quantizeRowQ4K(src_f32[k .. k + 256], q4_raw[Q4_K_BLOCK_BYTES..]);
    const gguf_buf = try gguf.buildSyntheticGgufForTest(allocator, gguf.DEFAULT_ALIGNMENT, &.{}, &.{
        .{ .name = "blk.0.attn_q.weight", .dims = &.{ 256, 2 }, .ggml_type = .q4_k, .data = &q4_raw },
    });
    defer allocator.free(gguf_buf);
    var gf = try gguf.GgufFile.parseSlice(allocator, gguf_buf);
    defer gf.deinit();
    var rep_gf = try repackFromGgufTensor(allocator, &gf, gf.findTensor("blk.0.attn_q.weight").?);
    defer rep_gf.deinit(allocator);
    try std.testing.expectEqual(GgmlKind.q4_k, rep_gf.kind);
    try std.testing.expectEqual(@as(u32, 64), rep_gf.r_total);

    // Verify interleaved RoPE head unpermutation: [hf0, hf2, hf1, hf3] -> [hf0, hf1, hf2, hf3]
    var rope_raw: [Q4_K_BLOCK_BYTES * 4]u8 = undefined;
    const perm_idx = [4]usize{ 0, 2, 1, 3 };
    for (0..4) |pr| {
        const s_off = (perm_idx[pr] % 2) * k;
        try quantizeRowQ4K(src_f32[s_off .. s_off + 256], rope_raw[pr * Q4_K_BLOCK_BYTES ..][0..Q4_K_BLOCK_BYTES]);
    }
    const rope_gguf = try gguf.buildSyntheticGgufForTest(allocator, gguf.DEFAULT_ALIGNMENT, &.{}, &.{
        .{ .name = "blk.0.attn_q.weight", .dims = &.{ 256, 4 }, .ggml_type = .q4_k, .data = &rope_raw },
    });
    defer allocator.free(rope_gguf);
    var gf_rope = try gguf.GgufFile.parseSlice(allocator, rope_gguf);
    defer gf_rope.deinit();
    var rep_unperm = try repackFromGgufTensorUnpermuteRope(allocator, &gf_rope, gf_rope.findTensor("blk.0.attn_q.weight").?, 4);
    defer rep_unperm.deinit(allocator);
    const dec_unperm = try allocator.alloc(f32, @as(usize, rep_unperm.r_total) * rep_unperm.k_cols);
    defer allocator.free(dec_unperm);
    try dequantRepackedToF32(&rep_unperm, dec_unperm);
    const dec_orig = try allocator.alloc(f32, @as(usize, rep_gf.r_total) * rep_gf.k_cols);
    defer allocator.free(dec_orig);
    try dequantRepackedToF32(&rep_gf, dec_orig);
    try std.testing.expectEqualSlices(f32, dec_orig[0..256], dec_unperm[0..256]);
    try std.testing.expectEqualSlices(f32, dec_orig[256..512], dec_unperm[256..512]);
    try std.testing.expectEqualSlices(f32, dec_orig[0..256], dec_unperm[512..768]);
    try std.testing.expectEqualSlices(f32, dec_orig[256..512], dec_unperm[768..1024]);
}

test "GgmlKind.repackedRowBytes covers expanded repacked scale/aux planes" {
    try std.testing.expectEqual(@as(usize, 148), try GgmlKind.q4_k.repackedRowBytes(256));
    try std.testing.expect((try GgmlKind.q4_k.repackedRowBytes(256)) > (try GgmlKind.q4_k.rowRawBytes(256)));
    try std.testing.expect((try GgmlKind.q5_k.repackedRowBytes(256)) > (try GgmlKind.q5_k.rowRawBytes(256)));
    try std.testing.expectEqual(try GgmlKind.q6_k.rowRawBytes(256), try GgmlKind.q6_k.repackedRowBytes(256));
    try std.testing.expect((try GgmlKind.iq4_xs.repackedRowBytes(256)) >= (try GgmlKind.iq4_xs.rowRawBytes(256)));
    try std.testing.expectEqual(try GgmlKind.iq4_nl.rowRawBytes(32), try GgmlKind.iq4_nl.repackedRowBytes(32));
    try std.testing.expectEqual(try GgmlKind.q8_0.rowRawBytes(32), try GgmlKind.q8_0.repackedRowBytes(32));
    try std.testing.expectEqual(try GgmlKind.q2_k.rowRawBytes(256), try GgmlKind.q2_k.repackedRowBytes(256));
    try std.testing.expectEqual(@as(usize, 114), try GgmlKind.q3_k.repackedRowBytes(256));
    try std.testing.expectEqual(try GgmlKind.iq2_xxs.rowRawBytes(256), try GgmlKind.iq2_xxs.repackedRowBytes(256));
    try std.testing.expectEqual(try GgmlKind.iq2_xs.rowRawBytes(256), try GgmlKind.iq2_xs.repackedRowBytes(256));
    try std.testing.expectEqual(try GgmlKind.iq2_s.rowRawBytes(256), try GgmlKind.iq2_s.repackedRowBytes(256));
    try std.testing.expectEqual(try GgmlKind.iq3_xxs.rowRawBytes(256), try GgmlKind.iq3_xxs.repackedRowBytes(256));
    try std.testing.expectEqual(try GgmlKind.iq3_s.rowRawBytes(256), try GgmlKind.iq3_s.repackedRowBytes(256));
    try std.testing.expectEqual(try GgmlKind.iq1_s.rowRawBytes(256), try GgmlKind.iq1_s.repackedRowBytes(256));
    try std.testing.expectEqual(@as(usize, 58), try GgmlKind.iq1_m.repackedRowBytes(256));
    try std.testing.expectEqual(@as(usize, 18), try GgmlKind.mxfp4.repackedRowBytes(32));
    for (ALL_KINDS) |k| {
        try std.testing.expectEqual(k, try GgmlKind.fromU32(@intFromEnum(k)));
        try std.testing.expectEqual(k, GgmlKind.fromGgufType(k.toGgufType()).?);
    }
}

test "canonical raw byte-level vectors for Q2_K, Q3_K, IQ2_*, IQ3_*, IQ1_*, MXFP4" {
    const allocator = std.testing.allocator;
    // Test raw deterministic byte patterns (non-zero across every bitfield, including sign parity bit 7,
    // high grid bits qh, negative/positive Q3_K scales, IQ1_S/IQ1_M +/-0.125 deltas, and MXFP4 subnormal E8M0=0/1).
    const new_kinds = [_]GgmlKind{ .q2_k, .q3_k, .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s, .iq1_m, .mxfp4 };
    for (new_kinds) |kind| {
        const bk = kind.blkElems();
        const raw_len = kind.rawBlockBytes();
        const raw = try allocator.alloc(u8, raw_len);
        defer allocator.free(raw);
        for (raw, 0..) |*b, idx| {
            b.* = @truncate((idx * 37 +% 19) ^ (@intFromEnum(kind) * 11));
        }
        // Set valid finite FP16 superblock scale(s) so raw pattern never hits NaN/Inf.
        const d_bits = f32ToF16Bits(0.25);
        const dm_bits = f32ToF16Bits(0.125);
        switch (kind) {
            .q2_k => {
                writeU16Le(raw[80..82], d_bits);
                writeU16Le(raw[82..84], dm_bits);
            },
            .q3_k => writeU16Le(raw[108..110], d_bits),
            .iq2_xxs, .iq2_xs, .iq2_s, .iq3_xxs, .iq3_s, .iq1_s => writeU16Le(raw[0..2], d_bits),
            .iq1_m => {
                // Embed d_bits into top 4 bits of sc[0..3] while keeping low 12 bits varied
                const sc_offs = [4]usize{ 48, 50, 52, 54 };
                const d_nibs = [4]u16{
                    (d_bits & 0x000F) << 12,
                    (d_bits & 0x00F0) << 8,
                    (d_bits & 0x0F00) << 4,
                    d_bits & 0xF000,
                };
                for (0..4) |w| {
                    const prev = readU16Le(raw[sc_offs[w] ..][0..2]) & 0x0FFF;
                    writeU16Le(raw[sc_offs[w] ..][0..2], prev | d_nibs[w]);
                }
            },
            .mxfp4 => raw[0] = 125, // 2^(125-128) = 0.125
            else => unreachable,
        }

        const out_raw = try allocator.alloc(f32, bk);
        defer allocator.free(out_raw);
        try dequantRow(kind, raw, out_raw);
        for (out_raw) |v| try std.testing.expect(std.math.isFinite(v));

        var rep = try repack(allocator, kind, raw, 1, bk);
        defer rep.deinit(allocator);
        const out_rep = try allocator.alloc(f32, @as(usize, rep.r_total) * bk);
        defer allocator.free(out_rep);
        try dequantRepackedToF32(&rep, out_rep);
        try std.testing.expectEqualSlices(f32, out_raw, out_rep[0..bk]);
    }
    // Verify MXFP4 subnormal E8M0=0 (2^-128) and E8M0=1 (2^-127) exact IEEE-754 decoding
    try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, 0x00200000))), e8m0ToF32Half(0));
    try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, 0x00400000))), e8m0ToF32Half(1));
    try std.testing.expectEqual(@as(f32, 0.5), e8m0ToF32Half(127));
    try std.testing.expectEqual(@as(f32, 1.0), e8m0ToF32Half(128));
}
