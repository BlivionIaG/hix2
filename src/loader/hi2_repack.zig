const std = @import("std");
const abi = @import("abi");

/// Normative Lloyd-Max unit Gaussian FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const GAUSS_LM_2 = [4]u16{ 0xbe0b, 0xb73f, 0x373f, 0x3e0b };
pub const GAUSS_LM_3 = [8]u16{ 0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
pub const GAUSS_LM_4 = [16]u16{
    0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b,
    0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177,
};

/// Normative symmetric uniform FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const UNIFORM_SYM_2 = [4]u16{ 0xbdf9, 0xb7f7, 0x37f7, 0x3df9 };
pub const UNIFORM_SYM_3 = [8]u16{ 0xc01a, 0xbddc, 0xbb08, 0xb4b0, 0x34b0, 0x3b08, 0x3ddc, 0x401a };
pub const UNIFORM_SYM_4 = [16]u16{
    0xc107, 0xc05c, 0xbf60, 0xbe09, 0xbcb1, 0xbab4, 0xb806, 0xb15d,
    0x315d, 0x3806, 0x3ab4, 0x3cb1, 0x3e09, 0x3f60, 0x405c, 0x4107,
};

pub const TpSliceParams = struct {
    k_global: u32,
    tp_world: u32,
    tp_rank: u32,
    lo: u32,
    hi: u32,
    k_local: u32,
    tile_lo: u32,
    tile_hi: u32,
    col_off: u32,
    act_offset: u32,
    k_pad: u32,
};

/// Exact HI2 v4.1 `slice_stack` rule for `down_proj` (`K_global = 1152` across `TP = 1, 2, 4`).
pub fn computeTpSliceParams(k_global: u32, tp_world: u32, tp_rank: u32) !TpSliceParams {
    if (tp_world == 0 or tp_rank >= tp_world or (k_global % tp_world) != 0) {
        return error.InvalidTpGeometry;
    }
    const k_local = k_global / tp_world;
    const lo = tp_rank * k_local;
    const hi = lo + k_local;
    const tile_lo = (lo / abi.HIX2_TILE) * abi.HIX2_TILE;
    const tile_hi = ((hi + abi.HIX2_TILE - 1) / abi.HIX2_TILE) * abi.HIX2_TILE;
    return .{
        .k_global = k_global,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .lo = lo,
        .hi = hi,
        .k_local = k_local,
        .tile_lo = tile_lo,
        .tile_hi = tile_hi,
        .col_off = tile_lo,
        .act_offset = lo - tile_lo,
        .k_pad = tile_hi - tile_lo,
    };
}

pub fn rowWordsV4(k: u32, nbits: u8) !u32 {
    if ((k % 32) != 0) return error.InvalidKAlignment;
    return switch (nbits) {
        2, 3, 4 => (k * nbits) / 32,
        else => error.UnsupportedNbits,
    };
}

/// Packs ascending logical codes `codes[0..k]` into HI2 v4 wire words (`out.len == k * nbits / 32`).
/// For `nbits == 3`, applies the normative `2+1` sign-magnitude bijection:
/// `c < 4 -> sign=1, mag=3-c`; `c >= 4 -> sign=0, mag=c-4`, producing `(w0, w1, w2)` per 32 weights.
pub fn packCodesV4(codes: []const u8, nbits: u8, out_words: []u32) !void {
    const k: u32 = @intCast(codes.len);
    const expected_words = try rowWordsV4(k, nbits);
    if (out_words.len != expected_words) return error.LengthMismatch;

    switch (nbits) {
        2 => {
            for (0..(codes.len / 16)) |w_idx| {
                var w: u32 = 0;
                for (0..16) |i| {
                    const c = codes[w_idx * 16 + i];
                    if (c >= 4) return error.InvalidCode;
                    w |= @as(u32, c) << @intCast(2 * i);
                }
                out_words[w_idx] = w;
            }
        },
        4 => {
            for (0..(codes.len / 8)) |w_idx| {
                var w: u32 = 0;
                for (0..8) |i| {
                    const c = codes[w_idx * 8 + i];
                    if (c >= 16) return error.InvalidCode;
                    w |= @as(u32, c) << @intCast(4 * i);
                }
                out_words[w_idx] = w;
            }
        },
        3 => {
            for (0..(codes.len / 32)) |g| {
                const base = g * 32;
                var w0: u32 = 0;
                var w1: u32 = 0;
                var w2: u32 = 0;
                for (0..32) |i| {
                    const c = codes[base + i];
                    if (c >= 8) return error.InvalidCode;
                    const neg = c < 4;
                    const sign: u32 = if (neg) 1 else 0;
                    const mag: u32 = if (neg) @as(u32, 3 - c) else @as(u32, c - 4);
                    if (i < 16) {
                        w0 |= mag << @intCast(2 * i);
                    } else {
                        w1 |= mag << @intCast(2 * (i - 16));
                    }
                    w2 |= sign << @intCast(i);
                }
                out_words[g * 3 + 0] = w0;
                out_words[g * 3 + 1] = w1;
                out_words[g * 3 + 2] = w2;
            }
        },
        else => return error.UnsupportedNbits,
    }
}

/// Inverse of `packCodesV4`, recovering ascending logical codes `out_codes[0..k]`.
pub fn unpackCodesV4(words: []const u32, nbits: u8, out_codes: []u8) !void {
    const k: u32 = @intCast(out_codes.len);
    const expected_words = try rowWordsV4(k, nbits);
    if (words.len != expected_words) return error.LengthMismatch;

    switch (nbits) {
        2 => {
            for (words, 0..) |w, w_idx| {
                for (0..16) |i| {
                    out_codes[w_idx * 16 + i] = @intCast((w >> @intCast(2 * i)) & 3);
                }
            }
        },
        4 => {
            for (words, 0..) |w, w_idx| {
                for (0..8) |i| {
                    out_codes[w_idx * 8 + i] = @intCast((w >> @intCast(4 * i)) & 0xF);
                }
            }
        },
        3 => {
            for (0..(out_codes.len / 32)) |g| {
                const w0 = words[g * 3 + 0];
                const w1 = words[g * 3 + 1];
                const w2 = words[g * 3 + 2];
                for (0..32) |i| {
                    const mag: u8 = if (i < 16)
                        @intCast((w0 >> @intCast(2 * i)) & 3)
                    else
                        @intCast((w1 >> @intCast(2 * (i - 16))) & 3);
                    const sign = ((w2 >> @intCast(i)) & 1) != 0;
                    out_codes[g * 32 + i] = if (sign) (3 - mag) else (4 + mag);
                }
            }
        },
        else => return error.UnsupportedNbits,
    }
}

/// Packs an 8-entry QAD/Gauss `fp16` codebook into 4 SGPR byte-split LUT words
/// `(pos_lo, pos_hi, neg_lo, neg_hi)` for zero-LDS `v_perm_b32` INT3 decode.
pub fn packCb3Sgpr(cb3: [8]u16) [4]u32 {
    var pos_lo: u32 = 0;
    var pos_hi: u32 = 0;
    var neg_lo: u32 = 0;
    var neg_hi: u32 = 0;
    for (0..4) |m| {
        const pv = cb3[4 + m];
        const nv = cb3[3 - m];
        const shift: u5 = @intCast(m * 8);
        pos_lo |= @as(u32, pv & 0xFF) << shift;
        pos_hi |= @as(u32, pv >> 8) << shift;
        neg_lo |= @as(u32, nv & 0xFF) << shift;
        neg_hi |= @as(u32, nv >> 8) << shift;
    }
    return .{ pos_lo, pos_hi, neg_lo, neg_hi };
}

pub const RawHi2Tensor = struct {
    r_total: u32,
    k_pad: u32,
    codes: []const u32,
    code_off: []const u32,
    row_scale: []const u16,
    row_nbits: []const u8,
    col_scale: ?[]const u16 = null,
    cb2: ?[4]u16 = null,
    cb3: ?[8]u16 = null,
    cb4: ?[16]u16 = null,
};

pub const RepackedSlice = struct {
    allocator: std.mem.Allocator,
    r_total: u32,
    k_pad: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    row_id: []u16,
    row_scale_sorted: []u16,
    inv_col_scale: ?[]u16,
    cb2: [4]u16,
    cb3: [8]u16,
    cb3_pack: [4]u32,
    cb4: [16]u16,
    w_i3: []u32, // [k_pad / 32 * 3, c3] K-first SoA
    w_i4: []u32, // [k_pad / 8, c4] K-first
    w_i2: []u32, // [k_pad / 16, c2] K-first

    pub fn deinit(self: *RepackedSlice) void {
        self.allocator.free(self.row_id);
        self.allocator.free(self.row_scale_sorted);
        if (self.inv_col_scale) |ics| self.allocator.free(ics);
        self.allocator.free(self.w_i3);
        self.allocator.free(self.w_i4);
        self.allocator.free(self.w_i2);
    }
};

/// Performs homogeneous width bucketing `[INT3 | INT4 | INT2]`, K-first SoA weight repacking,
/// `cb3_pack[4]` pre-packing, and `1.0 / col_scale` pre-inversion.
pub fn repackHi2Slice(allocator: std.mem.Allocator, raw: RawHi2Tensor) !RepackedSlice {
    if ((raw.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;
    if (raw.row_scale.len != raw.r_total or raw.row_nbits.len != raw.r_total) return error.LengthMismatch;
    if (raw.code_off.len != raw.r_total + 1) return error.LengthMismatch;

    var c3: u32 = 0;
    var c4: u32 = 0;
    var c2: u32 = 0;
    for (raw.row_nbits) |nb| {
        switch (nb) {
            3 => c3 += 1,
            4 => c4 += 1,
            2 => c2 += 1,
            else => return error.UnsupportedNbits,
        }
    }

    const r_tot: usize = raw.r_total;
    const row_id = try allocator.alloc(u16, r_tot);
    errdefer allocator.free(row_id);
    const row_scale_sorted = try allocator.alloc(u16, r_tot);
    errdefer allocator.free(row_scale_sorted);

    const ng3 = raw.k_pad / 32;
    const nw3 = ng3 * 3;
    const nw4 = raw.k_pad / 8;
    const nw2 = raw.k_pad / 16;

    const w_i3 = try allocator.alloc(u32, @as(usize, nw3) * c3);
    errdefer allocator.free(w_i3);
    const w_i4 = try allocator.alloc(u32, @as(usize, nw4) * c4);
    errdefer allocator.free(w_i4);
    const w_i2 = try allocator.alloc(u32, @as(usize, nw2) * c2);
    errdefer allocator.free(w_i2);

    var idx3: usize = 0;
    var idx4: usize = 0;
    var idx2: usize = 0;

    for (0..r_tot) |orig_r| {
        const nb = raw.row_nbits[orig_r];
        const w_start: usize = raw.code_off[orig_r];
        const w_end: usize = raw.code_off[orig_r + 1];
        const expected = try rowWordsV4(raw.k_pad, nb);
        if (w_end - w_start != expected or w_end > raw.codes.len) return error.LengthMismatch;
        const row_words = raw.codes[w_start..w_end];

        switch (nb) {
            3 => {
                const pos = idx3;
                idx3 += 1;
                row_id[pos] = @intCast(orig_r);
                row_scale_sorted[pos] = raw.row_scale[orig_r];
                for (0..nw3) |wi| {
                    w_i3[wi * c3 + pos] = row_words[wi];
                }
            },
            4 => {
                const pos = @as(usize, c3) + idx4;
                row_id[pos] = @intCast(orig_r);
                row_scale_sorted[pos] = raw.row_scale[orig_r];
                for (0..nw4) |wi| {
                    w_i4[wi * c4 + idx4] = row_words[wi];
                }
                idx4 += 1;
            },
            2 => {
                const pos = @as(usize, c3 + c4) + idx2;
                row_id[pos] = @intCast(orig_r);
                row_scale_sorted[pos] = raw.row_scale[orig_r];
                for (0..nw2) |wi| {
                    w_i2[wi * c2 + idx2] = row_words[wi];
                }
                idx2 += 1;
            },
            else => unreachable,
        }
    }

    var inv_col_scale: ?[]u16 = null;
    if (raw.col_scale) |cs| {
        if (cs.len != raw.k_pad) return error.LengthMismatch;
        const ics = try allocator.alloc(u16, cs.len);
        for (cs, 0..) |cs_bits, i| {
            const v: f64 = @floatCast(@as(f16, @bitCast(cs_bits)));
            const inv: f16 = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
            ics[i] = @bitCast(inv);
        }
        inv_col_scale = ics;
    }

    const cb2 = raw.cb2 orelse GAUSS_LM_2;
    const cb3 = raw.cb3 orelse GAUSS_LM_3;
    const cb4 = raw.cb4 orelse GAUSS_LM_4;

    return .{
        .allocator = allocator,
        .r_total = raw.r_total,
        .k_pad = raw.k_pad,
        .c3 = c3,
        .c4 = c4,
        .c2 = c2,
        .row_id = row_id,
        .row_scale_sorted = row_scale_sorted,
        .inv_col_scale = inv_col_scale,
        .cb2 = cb2,
        .cb3 = cb3,
        .cb3_pack = packCb3Sgpr(cb3),
        .cb4 = cb4,
        .w_i3 = w_i3,
        .w_i4 = w_i4,
        .w_i2 = w_i2,
    };
}

// ---------------------------------------------------------------------------
// .hix2pack Binary Cache Container (128-byte aligned payload slabs)
// ---------------------------------------------------------------------------

pub const HIX2PACK_MAGIC = [8]u8{ 'H', 'I', 'X', '2', 'P', 'K', '0', '1' };

pub const Hix2PackHeader = extern struct {
    magic: [8]u8 = HIX2PACK_MAGIC,
    version: u32 = 1,
    tp_world: u32,
    tp_rank: u32,
    r_total: u32,
    k_pad: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    has_inv_col_scale: u32,
    cb2: [4]u16,
    cb3: [8]u16,
    cb4: [16]u16,
    pad0: u32 = 0,
    w_i3_off: u64,
    w_i4_off: u64,
    w_i2_off: u64,
    row_id_off: u64,
    row_scale_off: u64,
    inv_col_scale_off: u64,
    total_bytes: u64,
};

fn alignUp128(v: u64) u64 {
    return (v + 127) & ~@as(u64, 127);
}

pub fn writeHix2Pack(allocator: std.mem.Allocator, s: *const RepackedSlice, tp_world: u32, tp_rank: u32) ![]u8 {
    const hdr_sz = alignUp128(@sizeOf(Hix2PackHeader));
    const w3_bytes: u64 = @intCast(s.w_i3.len * @sizeOf(u32));
    const w4_bytes: u64 = @intCast(s.w_i4.len * @sizeOf(u32));
    const w2_bytes: u64 = @intCast(s.w_i2.len * @sizeOf(u32));
    const rid_bytes: u64 = @intCast(s.row_id.len * @sizeOf(u16));
    const rs_bytes: u64 = @intCast(s.row_scale_sorted.len * @sizeOf(u16));
    const ics_bytes: u64 = if (s.inv_col_scale) |ics| @intCast(ics.len * @sizeOf(u16)) else 0;

    var cur: u64 = hdr_sz;
    const w_i3_off = cur;
    cur = alignUp128(cur + w3_bytes);
    const w_i4_off = cur;
    cur = alignUp128(cur + w4_bytes);
    const w_i2_off = cur;
    cur = alignUp128(cur + w2_bytes);
    const row_id_off = cur;
    cur = alignUp128(cur + rid_bytes);
    const row_scale_off = cur;
    cur = alignUp128(cur + rs_bytes);
    const inv_col_scale_off = cur;
    cur = alignUp128(cur + ics_bytes);

    const out = try allocator.alloc(u8, @intCast(cur));
    @memset(out, 0);

    const hdr = Hix2PackHeader{
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .r_total = s.r_total,
        .k_pad = s.k_pad,
        .c3 = s.c3,
        .c4 = s.c4,
        .c2 = s.c2,
        .has_inv_col_scale = if (s.inv_col_scale != null) 1 else 0,
        .cb2 = s.cb2,
        .cb3 = s.cb3,
        .cb4 = s.cb4,
        .w_i3_off = w_i3_off,
        .w_i4_off = w_i4_off,
        .w_i2_off = w_i2_off,
        .row_id_off = row_id_off,
        .row_scale_off = row_scale_off,
        .inv_col_scale_off = inv_col_scale_off,
        .total_bytes = cur,
    };
    @memcpy(out[0..@sizeOf(Hix2PackHeader)], std.mem.asBytes(&hdr));
    if (w3_bytes > 0) @memcpy(out[@intCast(w_i3_off)..][0..@intCast(w3_bytes)], std.mem.sliceAsBytes(s.w_i3));
    if (w4_bytes > 0) @memcpy(out[@intCast(w_i4_off)..][0..@intCast(w4_bytes)], std.mem.sliceAsBytes(s.w_i4));
    if (w2_bytes > 0) @memcpy(out[@intCast(w_i2_off)..][0..@intCast(w2_bytes)], std.mem.sliceAsBytes(s.w_i2));
    @memcpy(out[@intCast(row_id_off)..][0..@intCast(rid_bytes)], std.mem.sliceAsBytes(s.row_id));
    @memcpy(out[@intCast(row_scale_off)..][0..@intCast(rs_bytes)], std.mem.sliceAsBytes(s.row_scale_sorted));
    if (s.inv_col_scale) |ics| {
        @memcpy(out[@intCast(inv_col_scale_off)..][0..@intCast(ics_bytes)], std.mem.sliceAsBytes(ics));
    }
    return out;
}

pub fn readHix2Pack(allocator: std.mem.Allocator, blob: []const u8, expected_tp_world: u32, expected_tp_rank: u32) !RepackedSlice {
    if (blob.len < @sizeOf(Hix2PackHeader)) return error.InvalidHix2Pack;
    var hdr: Hix2PackHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), blob[0..@sizeOf(Hix2PackHeader)]);
    if (!std.mem.eql(u8, &hdr.magic, &HIX2PACK_MAGIC) or hdr.version != 1) return error.InvalidHix2Pack;
    if (hdr.tp_world != expected_tp_world or hdr.tp_rank != expected_tp_rank) return error.TpMismatch;
    if (hdr.total_bytes != blob.len) return error.InvalidHix2Pack;

    const nw3 = (hdr.k_pad / 32) * 3;
    const nw4 = hdr.k_pad / 8;
    const nw2 = hdr.k_pad / 16;

    const w_i3 = try allocator.alloc(u32, @as(usize, nw3) * hdr.c3);
    errdefer allocator.free(w_i3);
    const w_i4 = try allocator.alloc(u32, @as(usize, nw4) * hdr.c4);
    errdefer allocator.free(w_i4);
    const w_i2 = try allocator.alloc(u32, @as(usize, nw2) * hdr.c2);
    errdefer allocator.free(w_i2);
    const row_id = try allocator.alloc(u16, hdr.r_total);
    errdefer allocator.free(row_id);
    const row_scale_sorted = try allocator.alloc(u16, hdr.r_total);
    errdefer allocator.free(row_scale_sorted);

    if (w_i3.len > 0) @memcpy(std.mem.sliceAsBytes(w_i3), blob[@intCast(hdr.w_i3_off)..][0 .. w_i3.len * 4]);
    if (w_i4.len > 0) @memcpy(std.mem.sliceAsBytes(w_i4), blob[@intCast(hdr.w_i4_off)..][0 .. w_i4.len * 4]);
    if (w_i2.len > 0) @memcpy(std.mem.sliceAsBytes(w_i2), blob[@intCast(hdr.w_i2_off)..][0 .. w_i2.len * 4]);
    @memcpy(std.mem.sliceAsBytes(row_id), blob[@intCast(hdr.row_id_off)..][0 .. row_id.len * 2]);
    @memcpy(std.mem.sliceAsBytes(row_scale_sorted), blob[@intCast(hdr.row_scale_off)..][0 .. row_scale_sorted.len * 2]);

    var inv_col_scale: ?[]u16 = null;
    if (hdr.has_inv_col_scale != 0) {
        const ics = try allocator.alloc(u16, hdr.k_pad);
        @memcpy(std.mem.sliceAsBytes(ics), blob[@intCast(hdr.inv_col_scale_off)..][0 .. hdr.k_pad * 2]);
        inv_col_scale = ics;
    }

    return .{
        .allocator = allocator,
        .r_total = hdr.r_total,
        .k_pad = hdr.k_pad,
        .c3 = hdr.c3,
        .c4 = hdr.c4,
        .c2 = hdr.c2,
        .row_id = row_id,
        .row_scale_sorted = row_scale_sorted,
        .inv_col_scale = inv_col_scale,
        .cb2 = hdr.cb2,
        .cb3 = hdr.cb3,
        .cb3_pack = packCb3Sgpr(hdr.cb3),
        .cb4 = hdr.cb4,
        .w_i3 = w_i3,
        .w_i4 = w_i4,
        .w_i2 = w_i2,
    };
}

// ---------------------------------------------------------------------------
// FP64 CPU Reference Oracle (Quality-First Bit-Exact Verification)
// ---------------------------------------------------------------------------

fn pwSignF64(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% abi.HIX2_HASH_MUL;
    return if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
}

fn fwht128InplaceF64(tile: *[128]f64) void {
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |k| {
                const a = tile[i + k];
                const b = tile[i + k + step];
                tile[i + k] = a + b;
                tile[i + k + step] = a - b;
            }
        }
    }
    for (0..128) |j| tile[j] *= inv_sqrt128;
}

fn f16BitsToF64(bits: u16) f64 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn evalHi2GemvCpuF64(
    allocator: std.mem.Allocator,
    raw: RawHi2Tensor,
    x_f16: []const u16,
    m_tokens: u32,
    k_local: u32,
    act_offset: u32,
    col_off: u32,
    seed: u32,
    out_f16: []u16,
) !void {
    if (x_f16.len != @as(usize, m_tokens) * k_local) return error.LengthMismatch;
    if (out_f16.len != @as(usize, m_tokens) * raw.r_total) return error.LengthMismatch;
    if ((raw.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;

    const inv_cs: ?[]f16 = if (raw.col_scale) |cs| blk: {
        const buf = try allocator.alloc(f16, cs.len);
        for (cs, 0..) |bits, i| {
            const v = f16BitsToF64(bits);
            buf[i] = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
        }
        break :blk buf;
    } else null;
    defer if (inv_cs) |b| allocator.free(b);

    const cb2 = raw.cb2 orelse GAUSS_LM_2;
    const cb3 = raw.cb3 orelse GAUSS_LM_3;
    const cb4 = raw.cb4 orelse GAUSS_LM_4;

    const x_rot = try allocator.alloc(f64, raw.k_pad);
    defer allocator.free(x_rot);
    const row_codes = try allocator.alloc(u8, raw.k_pad);
    defer allocator.free(row_codes);

    const act_end = act_offset + k_local;
    const num_tiles = raw.k_pad / 128;

    for (0..m_tokens) |m| {
        const x_off = m * k_local;
        for (0..num_tiles) |t| {
            var tile: [128]f64 = undefined;
            for (0..128) |j| {
                const c: u32 = @intCast(t * 128 + j);
                if (c >= act_offset and c < act_end) {
                    var v = f16BitsToF64(x_f16[x_off + (c - act_offset)]);
                    if (inv_cs) |ics| v *= @floatCast(ics[c]);
                    tile[j] = v * pwSignF64(seed, col_off + c);
                } else {
                    tile[j] = 0.0;
                }
            }
            fwht128InplaceF64(&tile);
            @memcpy(x_rot[t * 128 ..][0..128], &tile);
        }

        for (0..raw.r_total) |r| {
            const nb = raw.row_nbits[r];
            const ws = raw.code_off[r];
            const we = raw.code_off[r + 1];
            try unpackCodesV4(raw.codes[ws..we], nb, row_codes);

            var acc: f64 = 0.0;
            for (0..raw.k_pad) |k| {
                const code = row_codes[k];
                const w_bits: u16 = switch (nb) {
                    2 => cb2[code],
                    3 => cb3[code],
                    4 => cb4[code],
                    else => return error.UnsupportedNbits,
                };
                acc += f16BitsToF64(w_bits) * x_rot[k];
            }
            const sc = f16BitsToF64(raw.row_scale[r]);
            const out_h: f16 = @floatCast(acc * sc);
            out_f16[m * raw.r_total + r] = @bitCast(out_h);
        }
    }
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "packCodesV4 / unpackCodesV4 exact round-trip for 2, 3, 4 bits" {
    const allocator = std.testing.allocator;
    const k: usize = 256;
    const codes = try allocator.alloc(u8, k);
    defer allocator.free(codes);
    const decoded = try allocator.alloc(u8, k);
    defer allocator.free(decoded);

    for ([_]u8{ 2, 3, 4 }) |nb| {
        const mod: u8 = @as(u8, 1) << @intCast(nb);
        for (codes, 0..) |*dst, i| {
            dst.* = @intCast((i * 7 + nb * 3) % mod);
        }
        const nw = try rowWordsV4(k, nb);
        const words = try allocator.alloc(u32, nw);
        defer allocator.free(words);

        try packCodesV4(codes, nb, words);
        try unpackCodesV4(words, nb, decoded);
        try std.testing.expectEqualSlices(u8, codes, decoded);
    }
}

test "packCb3Sgpr matches asymmetric QAD cb3 decode semantics" {
    // Asymmetric QAD codebook (negative != -positive)
    const cb3 = [8]u16{ 0xc055, 0xbd71, 0xba12, 0xb3e0, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
    const pack = packCb3Sgpr(cb3);

    // Simulate decode_i3_pair for every (m0, s0) and (m1, s1)
    for (0..8) |c0| {
        const neg0 = c0 < 4;
        const s0: u32 = if (neg0) 1 else 0;
        const m0: u32 = if (neg0) @intCast(3 - c0) else @intCast(c0 - 4);
        for (0..8) |c1| {
            const neg1 = c1 < 4;
            const s1: u32 = if (neg1) 1 else 0;
            const m1: u32 = if (neg1) @intCast(3 - c1) else @intCast(c1 - 4);

            const m2 = m0 | (m1 << 2);
            const s2 = s0 | (s1 << 1);

            const pos0_lo: u8 = @intCast((pack[0] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const pos0_hi: u8 = @intCast((pack[1] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const pos1_lo: u8 = @intCast((pack[0] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);
            const pos1_hi: u8 = @intCast((pack[1] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);

            const neg0_lo: u8 = @intCast((pack[2] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const neg0_hi: u8 = @intCast((pack[3] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const neg1_lo: u8 = @intCast((pack[2] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);
            const neg1_hi: u8 = @intCast((pack[3] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);

            const out0: u16 = if ((s2 & 1) != 0)
                (@as(u16, neg0_hi) << 8) | neg0_lo
            else
                (@as(u16, pos0_hi) << 8) | pos0_lo;
            const out1: u16 = if ((s2 & 2) != 0)
                (@as(u16, neg1_hi) << 8) | neg1_lo
            else
                (@as(u16, pos1_hi) << 8) | pos1_lo;

            try std.testing.expectEqual(cb3[c0], out0);
            try std.testing.expectEqual(cb3[c1], out1);
        }
    }
}

test "computeTpSliceParams exact alignment on K=1152 for TP=1,2,4" {
    const p1 = try computeTpSliceParams(1152, 1, 0);
    try std.testing.expectEqual(@as(u32, 0), p1.col_off);
    try std.testing.expectEqual(@as(u32, 0), p1.act_offset);
    try std.testing.expectEqual(@as(u32, 1152), p1.k_local);
    try std.testing.expectEqual(@as(u32, 1152), p1.k_pad);

    const p2_r1 = try computeTpSliceParams(1152, 2, 1);
    try std.testing.expectEqual(@as(u32, 576), p2_r1.k_local);
    try std.testing.expectEqual(@as(u32, 512), p2_r1.col_off);
    try std.testing.expectEqual(@as(u32, 64), p2_r1.act_offset);
    try std.testing.expectEqual(@as(u32, 640), p2_r1.k_pad);

    const p4_r3 = try computeTpSliceParams(1152, 4, 3);
    try std.testing.expectEqual(@as(u32, 288), p4_r3.k_local);
    try std.testing.expectEqual(@as(u32, 768), p4_r3.col_off);
    try std.testing.expectEqual(@as(u32, 96), p4_r3.act_offset);
    try std.testing.expectEqual(@as(u32, 384), p4_r3.k_pad);
}

test "repackHi2Slice and .hix2pack serialize/deserialize round-trip" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 6;
    const k_pad: u32 = 256;
    const nbits = [_]u8{ 4, 3, 2, 3, 4, 2 };
    const row_scale = [_]u16{ 0x3c00, 0x4000, 0x3800, 0x3c00, 0x3e00, 0x3a00 };

    var col_scale: [k_pad]u16 = undefined;
    for (&col_scale, 0..) |*dst, i| {
        const h: f16 = @floatCast(1.0 + 0.1 * @as(f64, @floatFromInt(i % 7)));
        dst.* = @bitCast(h);
    }

    var codes = std.ArrayList(u32).empty;
    defer codes.deinit(allocator);
    var code_off: [r_total + 1]u32 = undefined;
    var cur_off: u32 = 0;

    const tmp_codes = try allocator.alloc(u8, k_pad);
    defer allocator.free(tmp_codes);

    for (0..r_total) |r| {
        code_off[r] = cur_off;
        const nb = nbits[r];
        const mod: u8 = @as(u8, 1) << @intCast(nb);
        for (tmp_codes, 0..) |*c, idx| c.* = @intCast((r * 13 + idx * 5) % mod);
        const nw = try rowWordsV4(k_pad, nb);
        const ws = try allocator.alloc(u32, nw);
        defer allocator.free(ws);
        try packCodesV4(tmp_codes, nb, ws);
        try codes.appendSlice(allocator, ws);
        cur_off += nw;
    }
    code_off[r_total] = cur_off;

    const raw = RawHi2Tensor{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes.items,
        .code_off = &code_off,
        .row_scale = &row_scale,
        .row_nbits = &nbits,
        .col_scale = &col_scale,
    };

    var rep = try repackHi2Slice(allocator, raw);
    defer rep.deinit();

    try std.testing.expectEqual(@as(u32, 2), rep.c3);
    try std.testing.expectEqual(@as(u32, 2), rep.c4);
    try std.testing.expectEqual(@as(u32, 2), rep.c2);
    try std.testing.expectEqualSlices(u16, &.{ 1, 3, 0, 4, 2, 5 }, rep.row_id);

    const blob = try writeHix2Pack(allocator, &rep, 2, 1);
    defer allocator.free(blob);

    var rep2 = try readHix2Pack(allocator, blob, 2, 1);
    defer rep2.deinit();

    try std.testing.expectEqualSlices(u16, rep.row_id, rep2.row_id);
    try std.testing.expectEqualSlices(u16, rep.row_scale_sorted, rep2.row_scale_sorted);
    try std.testing.expectEqualSlices(u32, rep.w_i3, rep2.w_i3);
    try std.testing.expectEqualSlices(u32, rep.w_i4, rep2.w_i4);
    try std.testing.expectEqualSlices(u32, rep.w_i2, rep2.w_i2);
    try std.testing.expectEqualSlices(u16, rep.inv_col_scale.?, rep2.inv_col_scale.?);
    try std.testing.expectEqualSlices(u32, &rep.cb3_pack, &rep2.cb3_pack);
}
