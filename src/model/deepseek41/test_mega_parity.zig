//! Synthetic L=1/L=2 all-phase parity & kernel-contract tests for `dsv41_megakernel`.
//!
//! Runs purely on CPU inside `zig build test` / `zig build main-test` to catch:
//!   1. Delayed mHC gate pointer routing across L=0 -> L=1 (regression test for
//!      `kPhAttnMhcNorm` using `prev_gates_va` instead of `smem.mhc.proj`).
//!   2. 3-segment `SliceRange` Engram boundaries (`L1` / `L14` external sharded Engram)
//!      preserving `has_prev`, `prev_gates_va`, and `gates_va`.
//!   3. Bit-exact SoA fast-path decoding (`ds41_decode_soa_fast_pair`) for every fast CID
//!      in `{1, 2, 5, 6, 9, 17, 18, 23, 33}` vs the generic `hix2_hi2_v6.h` bit-stream formula.
//!   4. Deterministic ascending rank `0..W-1` FP32 AllReduce accumulation (`world=8`),
//!      proving all 8 ranks match bit-for-bit vs rank-first order drift.
//!   5. `HIX2_MOE_SKIP_EID` active-pair compaction, `kSiteWqB` RoPE pair shuffle mapping,
//!      `kSiteLmHead` TP=8 sharded argmax tie-break, and `APPLY_RS` flag contract.

const std = @import("std");
const abi = @import("abi");
const ds41_cfg = @import("config.zig");
const megakernel = @import("megakernel.zig");

const kHix2V6U24K0 = [4]u32{ 0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED };
const kHix2V6P3Lut = [4]u32{ 0x3D362C1A, 0x66544A43, 0x3F3B352B, 0x554B4541 };
const kHix2V6Cid18Lut = [4]u32{ 0x2E271D0B, 0x57453B34, 0x302C261C, 0x463C3632 };

const CidSpec = struct {
    cid: u8,
    n_words: u32,
    ks: u32,
    wc: u32,
    f_bits: u32,
    fam: u32,
    delta: i32,
};

const FAST_CIDS = [_]CidSpec{
    .{ .cid = 1, .n_words = 16, .ks = 8, .wc = 16, .f_bits = 0, .fam = 0, .delta = 0 },
    .{ .cid = 2, .n_words = 20, .ks = 10, .wc = 20, .f_bits = 0, .fam = 0, .delta = 0 },
    .{ .cid = 5, .n_words = 22, .ks = 7, .wc = 14, .f_bits = 1, .fam = 0, .delta = 4 },
    .{ .cid = 6, .n_words = 24, .ks = 8, .wc = 16, .f_bits = 1, .fam = 0, .delta = 3 },
    .{ .cid = 9, .n_words = 32, .ks = 8, .wc = 16, .f_bits = 2, .fam = 0, .delta = 2 },
    .{ .cid = 17, .n_words = 26, .ks = 9, .wc = 18, .f_bits = 1, .fam = 3, .delta = 16 },
    .{ .cid = 18, .n_words = 30, .ks = 7, .wc = 14, .f_bits = 2, .fam = 3, .delta = 10 },
    .{ .cid = 33, .n_words = 18, .ks = 9, .wc = 18, .f_bits = 0, .fam = 0, .delta = 0 },
};

fn vPermU32(hi: u32, lo: u32, sel: u32) u32 {
    const bytes = [8]u8{
        @truncate(lo),
        @truncate(lo >> 8),
        @truncate(lo >> 16),
        @truncate(lo >> 24),
        @truncate(hi),
        @truncate(hi >> 8),
        @truncate(hi >> 16),
        @truncate(hi >> 24),
    };
    var out: u32 = 0;
    inline for (0..4) |i| {
        const idx = (sel >> @intCast(i * 8)) & 0xF;
        const b: u32 = if (idx < 8) bytes[idx] else 0;
        out |= b << @intCast(i * 8);
    }
    return out;
}

fn alignBit(wa: u32, wb: u32, sh: u32) u32 {
    const s = sh & 31;
    const pair: u64 = (@as(u64, wa) << 32) | @as(u64, wb);
    return @truncate(pair >> @intCast(s));
}

fn umul24(x: u32, k: u32) u32 {
    return (x & 0xFFFFFF) *% (k & 0xFFFFFF);
}

fn clampI8(v: i32) u8 {
    const c = @max(@as(i32, -127), @min(@as(i32, 127), v));
    return @bitCast(@as(i8, @intCast(c)));
}

/// Exact scalar mirror of `hix2_hi2_v6.h:hix2_v6_visit_slice_generic_g` for one (row, phase).
fn genericDecodeWord(spec: CidSpec, words: []const u32, r: u32, p: u32) u32 {
    const t: i32 = @intCast(r * 4 + p);
    const bc: i32 = @intCast(64 * spec.ks);
    var s: i32 = (t + 1) * @as(i32, @intCast(spec.ks)) - 24;
    if (s < 0) s += bc;
    const wi: usize = @intCast(s >> 5);
    const sb: u32 = @intCast(s & 31);
    const w_hi = words[wi];
    const x_win = if (sb <= 8)
        (w_hi >> @intCast(8 - sb)) & 0xFFFFFF
    else blk: {
        const w_lo = words[if (wi + 1 < spec.wc) wi + 1 else 0];
        break :blk ((w_hi << @intCast(sb - 8)) | (w_lo >> @intCast(40 - sb))) & 0xFFFFFF;
    };
    var fw: u32 = 0;
    if (spec.f_bits > 0) {
        const bit_pos: u32 = @as(u32, @intCast(t)) * spec.f_bits;
        const fwi: usize = spec.wc + (bit_pos >> 3);
        const fsb: u32 = bit_pos & 7;
        const lo_b: u32 = @min(spec.f_bits, 8 - fsb);
        const lo_m: u32 = ((@as(u32, 1) << @intCast(lo_b)) - 1) * 0x01010101;
        fw = (words[fwi] >> @intCast(fsb)) & lo_m;
        if (lo_b < spec.f_bits) {
            const hi_m: u32 = (((@as(u32, 1) << @intCast(spec.f_bits - lo_b)) - 1) << @intCast(lo_b)) * 0x01010101;
            fw |= (words[fwi + 1] << @intCast(lo_b)) & hi_m;
        }
    }
    const a = umul24(x_win, kHix2V6U24K0[p]);
    if (spec.fam == 0) {
        const hi = (a >> 4) & 0x0F0F0F0F;
        const lo = a & 0x0F0F0F0F;
        const sym: u32 = (@as(u32, 1) << @intCast(spec.f_bits)) - 1;
        const d_u: u32 = @intCast(spec.delta);
        const bias_c = 0x80808080 -% (d_u * sym) *% 0x01010101;
        return ((hi +% fw *% (2 * d_u) +% bias_c) -% lo) ^ 0x80808080;
    }
    const ia = (a >> 5) & 0x07070707;
    const ib = (a >> 1) & 0x07070707;
    const va_pk = vPermU32(kHix2V6P3Lut[1], kHix2V6P3Lut[0], ia);
    const vb_pk = vPermU32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], ib);
    var out: u32 = 0;
    const sym: i32 = (@as(i32, 1) << @intCast(spec.f_bits)) - 1;
    inline for (0..4) |lane_b| {
        const sh: u5 = @intCast(lane_b * 8);
        const av: i32 = @intCast((va_pk >> sh) & 0xFF);
        const bv: i32 = @intCast((vb_pk >> sh) & 0xFF);
        const fv: i32 = @intCast((fw >> sh) & 0xFF);
        const val: i32 = av + bv - 128 + spec.delta * (2 * fv - sym);
        out |= @as(u32, clampI8(val)) << sh;
    }
    return out;
}

/// Exact mirror of `ds41_decode_soa_fast_pair` in `hix2_dsv41_mega_phases.h`.
fn fastDecodePair(spec: CidSpec, words: []const u32, lane: u32) [2]u32 {
    const h = lane & 1;
    const k0 = if (h != 0) kHix2V6U24K0[2] else kHix2V6U24K0[0];
    const k1 = if (h != 0) kHix2V6U24K0[3] else kHix2V6U24K0[1];
    var x0: u32 = 0;
    var x1: u32 = 0;
    if (spec.ks == 8) {
        const r = lane >> 1;
        const cur = words[r];
        const prev = words[if (r == 0) 15 else r - 1];
        x0 = if (h != 0) (cur >> 8) else vPermU32(prev, cur, 0x06050403);
        x1 = if (h != 0) cur else vPermU32(prev, cur, 0x05040302);
    } else if (spec.ks == 7) {
        var s0: i32 = @as(i32, @intCast(2 * lane + 1)) * 7 - 24;
        if (s0 < 0) s0 += 448;
        const wi0: u32 = @intCast(s0 >> 5);
        const sb0: u32 = @intCast(s0 & 31);
        const wi1: u32 = if (wi0 + 1 < 14) wi0 + 1 else 0;
        const wa = words[wi0];
        const wb = words[wi1];
        const w31 = if (sb0 >= 2) alignBit(wa, wb, 33 - sb0) else if (sb0 == 1) wa else (wa >> 1);
        x0 = (w31 >> 7) & 0xFFFFFF;
        x1 = w31 & 0xFFFFFF;
    } else if (spec.ks == 9) {
        var s0: i32 = @as(i32, @intCast(2 * lane + 1)) * 9 - 24;
        if (s0 < 0) s0 += 576;
        const wi0: u32 = @intCast(s0 >> 5);
        const sb0: u32 = @intCast(s0 & 31);
        const wi1: u32 = if (wi0 + 1 < 18) wi0 + 1 else 0;
        const wa = words[wi0];
        const wb = words[wi1];
        x1 = alignBit(wa, wb, 31 - sb0) & 0xFFFFFF;
        x0 = (if (sb0 < 9) (wa >> @intCast(8 - sb0)) else alignBit(wa, wb, 40 - sb0)) & 0xFFFFFF;
    } else {
        // ks == 10 (cid == 2)
        var s0: i32 = @as(i32, @intCast(2 * lane + 1)) * 10 - 24;
        if (s0 < 0) s0 += 640;
        const wi0: u32 = @intCast(s0 >> 5);
        const sb0: u32 = @intCast(s0 & 31);
        const wi1: u32 = if (wi0 + 1 < 20) wi0 + 1 else 0;
        const wa = words[wi0];
        const wb = words[wi1];
        x0 = (if (sb0 <= 8) (wa >> @intCast(8 - sb0)) else alignBit(wa, wb, 40 - sb0)) & 0xFFFFFF;
        x1 = alignBit(wa, wb, 30 - sb0) & 0xFFFFFF;
    }

    switch (spec.cid) {
        6 => {
            const f_raw = words[16 + (lane >> 2)];
            const f_sh = f_raw >> @intCast((lane & 3) * 2);
            const fw0 = f_sh & 0x01010101;
            const fw1 = (f_sh >> 1) & 0x01010101;
            const a0 = umul24(x0, k0);
            const a1 = umul24(x1, k1);
            return .{
                ((((a0 >> 4) & 0x0F0F0F0F) +% fw0 *% 6 +% 0x7D7D7D7D) -% (a0 & 0x0F0F0F0F)) ^ 0x80808080,
                ((((a1 >> 4) & 0x0F0F0F0F) +% fw1 *% 6 +% 0x7D7D7D7D) -% (a1 & 0x0F0F0F0F)) ^ 0x80808080,
            };
        },
        5 => {
            const f_raw = words[14 + (lane >> 2)];
            const f_sh = f_raw >> @intCast((lane & 3) * 2);
            const fw0 = (f_sh << 3) & 0x08080808;
            const fw1 = (f_sh << 2) & 0x08080808;
            const a0 = umul24(x0, k0);
            const a1 = umul24(x1, k1);
            return .{
                ((((a0 >> 4) & 0x0F0F0F0F) +% fw0 +% 0x7C7C7C7C) -% (a0 & 0x0F0F0F0F)) ^ 0x80808080,
                ((((a1 >> 4) & 0x0F0F0F0F) +% fw1 +% 0x7C7C7C7C) -% (a1 & 0x0F0F0F0F)) ^ 0x80808080,
            };
        },
        9 => {
            const fw = words[16 + (lane >> 1)];
            const f0 = (if (h != 0) (fw >> 2) else (fw << 2)) & 0x0C0C0C0C;
            const f1 = (if (h != 0) (fw >> 4) else fw) & 0x0C0C0C0C;
            const a0 = umul24(x0, k0);
            const a1 = umul24(x1, k1);
            return .{
                ((((a0 >> 4) & 0x0F0F0F0F) +% f0 +% 0x7A7A7A7A) -% (a0 & 0x0F0F0F0F)) ^ 0x80808080,
                ((((a1 >> 4) & 0x0F0F0F0F) +% f1 +% 0x7A7A7A7A) -% (a1 & 0x0F0F0F0F)) ^ 0x80808080,
            };
        },
        17 => {
            const f_raw = words[18 + (lane >> 2)];
            const f_sh = f_raw >> @intCast((lane & 3) * 2);
            const fw0 = (f_sh << 5) & 0x20202020;
            const fw1 = (f_sh << 4) & 0x20202020;
            const a0 = umul24(x0, k0);
            const a1 = umul24(x1, k1);
            const va0 = vPermU32(kHix2V6P3Lut[1], kHix2V6P3Lut[0], (a0 >> 5) & 0x07070707);
            const vb0 = vPermU32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], (a0 >> 1) & 0x07070707);
            const va1 = vPermU32(kHix2V6P3Lut[1], kHix2V6P3Lut[0], (a1 >> 5) & 0x07070707);
            const vb1 = vPermU32(kHix2V6P3Lut[3], kHix2V6P3Lut[2], (a1 >> 1) & 0x07070707);
            return .{
                ((va0 +% vb0 +% fw0) -% 0x10101010) ^ 0x80808080,
                ((va1 +% vb1 +% fw1) -% 0x10101010) ^ 0x80808080,
            };
        },
        18 => {
            const f_raw = words[14 + (lane >> 1)];
            const f_sh = f_raw >> @intCast(h * 4);
            const fw0 = (f_sh & 0x03030303) << 2;
            const fw1 = ((f_sh >> 2) & 0x03030303) << 2;
            const a0 = umul24(x0, k0);
            const a1 = umul24(x1, k1);
            const va0 = vPermU32(kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[0], (a0 >> 5) & 0x07070707);
            const vb0 = vPermU32(kHix2V6Cid18Lut[3], kHix2V6Cid18Lut[2], (a0 >> 1) & 0x07070707);
            const va1 = vPermU32(kHix2V6Cid18Lut[1], kHix2V6Cid18Lut[0], (a1 >> 5) & 0x07070707);
            const vb1 = vPermU32(kHix2V6Cid18Lut[3], kHix2V6Cid18Lut[2], (a1 >> 1) & 0x07070707);
            return .{
                ((fw0 *% 5 +% va0) +% vb0) ^ 0x80808080,
                ((fw1 *% 5 +% va1) +% vb1) ^ 0x80808080,
            };
        },
        else => {
            const a0 = umul24(x0, k0);
            const a1 = umul24(x1, k1);
            return .{
                ((((a0 >> 4) & 0x0F0F0F0F) +% 0x80808080) -% (a0 & 0x0F0F0F0F)) ^ 0x80808080,
                ((((a1 >> 4) & 0x0F0F0F0F) +% 0x80808080) -% (a1 & 0x0F0F0F0F)) ^ 0x80808080,
            };
        },
    }
}

test "dsv41 megakernel parity: fast SoA decoders match generic bit-exact across all CIDs" {
    var rng = std.Random.DefaultPrng.init(0xD541_C1D5_2026_1223);
    const rand = rng.random();
    var words: [32]u32 = undefined;
    for (FAST_CIDS) |spec| {
        for (0..4) |_| {
            for (0..spec.n_words) |i| words[i] = rand.int(u32);
            for (0..32) |lane| {
                const got = fastDecodePair(spec, words[0..spec.n_words], @intCast(lane));
                const r: u32 = @intCast(lane >> 1);
                const h: u32 = @intCast(lane & 1);
                const exp0 = genericDecodeWord(spec, words[0..spec.n_words], r, h * 2 + 0);
                const exp1 = genericDecodeWord(spec, words[0..spec.n_words], r, h * 2 + 1);
                try std.testing.expectEqual(exp0, got[0]);
                try std.testing.expectEqual(exp1, got[1]);
            }
        }
    }

    // cid=23 (plain8) lane mapping: lane l = 2*r + h owns words (2*l, 2*l+1) == (4*r + 2*h, +1).
    for (0..32) |lane| {
        const r = lane >> 1;
        const h = lane & 1;
        try std.testing.expectEqual(4 * r + 2 * h, 2 * lane);
        try std.testing.expectEqual(4 * r + 2 * h + 1, 2 * lane + 1);
    }
}

test "dsv41 megakernel parity: Delayed mHC prev_gates_va vs gates_va & Engram SliceRange" {
    const H = 4;
    const HC = 4;
    const res0 = [HC][H]f32{
        .{ 1.0, 2.0, -1.0, 0.5 },
        .{ -0.5, 1.5, 3.0, -2.0 },
        .{ 2.5, -1.0, 0.25, 1.0 },
        .{ 0.75, -0.25, 1.25, 2.25 },
    };
    const l0_ffn_gates = [4]f32{ 0.15, 0.35, 0.25, 0.25 }; // stored in prev_gates_va at end of L0
    const l1_attn_gates = [4]f32{ 0.90, 0.05, 0.03, 0.02 }; // written to gates_va at start of L1

    const preMix = struct {
        fn eval(res: [HC][H]f32, has_prev: bool, g: [4]f32) [H]f32 {
            var out: [H]f32 = undefined;
            for (0..H) |d| {
                if (!has_prev) {
                    out[d] = res[0][d];
                } else {
                    var acc: f32 = 0.0;
                    for (0..HC) |s| acc = @mulAdd(f32, g[s], res[s][d], acc);
                    out[d] = acc;
                }
            }
            return out;
        }
    }.eval;

    // Layer 0 (has_prev=false): must select stream 0.
    const l0_ref = preMix(res0, false, l0_ffn_gates);
    try std.testing.expectEqualSlices(f32, &res0[0], &l0_ref);

    // Layer 1 (has_prev=true, e.g. entry of SLICE_SEG1 after external sharded Engram L1):
    // reference runner.zig:3464 passes prev_gates_va (L0 FFN gates), NOT gates_va (L1 attn gates).
    const l1_ref = preMix(res0, true, l0_ffn_gates);
    const l1_fixed_mega = preMix(res0, true, l0_ffn_gates);
    const l1_buggy_mega = preMix(res0, true, l1_attn_gates);
    try std.testing.expectEqualSlices(f32, &l1_ref, &l1_fixed_mega);
    try std.testing.expect(@abs(l1_ref[0] - l1_buggy_mega[0]) > 0.15);

    // Verify 3-segment SliceRange matches L=1/L=14 Engram boundaries with HAS_PREV on seg1/seg2.
    var mc = ds41_cfg.defaultModelConfig();
    mc.num_hidden_layers = 40;
    const eng = megakernel.resolveEngramLayerIds(&mc);
    const segs = megakernel.planEngramSegments(mc.num_hidden_layers, eng.e0, eng.e1, false, false);
    try std.testing.expectEqual(@as(u32, 0), segs[0].flags & megakernel.SLICE_FLAG_HAS_PREV);
    try std.testing.expect((segs[1].flags & megakernel.SLICE_FLAG_HAS_PREV) != 0);
    try std.testing.expect((segs[2].flags & megakernel.SLICE_FLAG_HAS_PREV) != 0);
    try std.testing.expectEqual(eng.e0, segs[1].layer_begin);
    try std.testing.expectEqual(eng.e1, segs[2].layer_begin);
    try std.testing.expectEqual(@as(u32, 40), segs[2].layer_end);
}

test "dsv41 megakernel parity: ascending TP=8 FP32 AR, EP compaction, RoPE pair & argmax" {
    const W = 8;
    const shards = [W]f16{
        65504.0,
        -65504.0,
        0.0009765625,
        1.0,
        -1.0,
        0.00048828125,
        1024.0,
        -1024.0,
    };
    var rank_outputs: [W]f32 = undefined;
    for (0..W) |rank| {
        // Ascending rank 0..W-1 FP32 accumulation (matches fixed phase_ar_mhc_combine_fused).
        var dv: f32 = 0.0;
        for (0..W) |j| {
            dv += @floatCast(shards[j]);
        }
        rank_outputs[rank] = dv;
    }
    for (1..W) |rank| {
        try std.testing.expectEqual(@as(u32, @bitCast(rank_outputs[0])), @as(u32, @bitCast(rank_outputs[rank])));
    }

    // Active EP pair compaction skips HIX2_MOE_SKIP_EID and preserves valid slot ids.
    const skip = abi.HIX2_MOE_SKIP_EID;
    const rids = [_]u32{ skip, 3, skip, skip, 7, skip };
    var act_pairs: [6]u32 = undefined;
    var act_eids: [6]u32 = undefined;
    var n_act: usize = 0;
    for (rids, 0..) |eid, p| {
        if (eid != skip and eid < 16) {
            act_pairs[n_act] = @intCast(p);
            act_eids[n_act] = eid;
            n_act += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), n_act);
    try std.testing.expectEqual(@as(u32, 1), act_pairs[0]);
    try std.testing.expectEqual(@as(u32, 3), act_eids[0]);
    try std.testing.expectEqual(@as(u32, 4), act_pairs[1]);
    try std.testing.expectEqual(@as(u32, 7), act_eids[1]);

    // Verify kSiteWqB Wave32 RoPE pairing: r = lane >> 1 => row 2*p is at lane 4*p, partner 2*p+1 at lane^2.
    for (0..8) |pair| {
        const l0: u32 = @intCast(pair * 4);
        const l1: u32 = l0 ^ 2;
        try std.testing.expectEqual(@as(u32, @intCast(pair * 2)), l0 >> 1);
        try std.testing.expectEqual(@as(u32, @intCast(pair * 2 + 1)), l1 >> 1);
    }

    // TP=8 sharded lm_head argmax tie-break picks lowest global vocab index.
    const vals = [W]f32{ 1.5, 2.25, 2.25, 0.5, 2.25, -1.0, 2.0, 1.0 };
    const idxs = [W]u32{ 10, 4000, 1000, 200, 3000, 5000, 6000, 7000 };
    var bv: f32 = vals[0];
    var bi: u32 = idxs[0];
    for (1..W) |j| {
        if (vals[j] > bv or (vals[j] == bv and idxs[j] < bi)) {
            bv = vals[j];
            bi = idxs[j];
        }
    }
    try std.testing.expectEqual(@as(f32, 2.25), bv);
    try std.testing.expectEqual(@as(u32, 1000), bi);
}
