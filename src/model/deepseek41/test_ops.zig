//! DeepSeek-V4.1 Metal Kernel Parity (vs CPU f64 Oracle) & Standalone 10s Microbench Gate
//!
//! Tests:
//!   - HI2 v6.2 Metal codec (mixed AoS + SoA, outer_svh, rot_out=1/128, blk_scale, FWHT-128 quant,
//!     SIMD32 GEMV, two-pass decode_to_i8 + Metal 4 NAX matmul2d prefill)
//!   - DeepSeek-V4.1 Delayed mHC (gates + Sinkhorn-20 + pre_mix + combine + collapse)
//!   - DeepSeek-V4.1 Sparse MLA (YaRN partial RoPE + inverse RoPE, 2:1 compress pool,
//!     32-head indexer score + topk + candidate blocks, causal SWA + sparse MLA + attn_sink)
//!   - DeepSeek-V4.1 MoE (sqrtsoftplus + noaux_tc router, clamped SwiGLU, moe_accum, BF16 dense GEMV)
//!
//! Run:
//!   `hix2 test deepseek41 --backend metal`
//!   `hix2 bench deepseek41-kernels --backend metal --iters 50`

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");

const xs32 = util.common.xs32;

const Hix2V6UnrotOut128ArgsMetal = extern struct {
    in_va: u64,
    out_va: u64,
    row_scale_va: u64,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    seed: u32,
    is_f32: u32,
    out_stride: u32,
};

const Hix2Ds41Bf16GemvArgs = extern struct {
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    w_is_bf16: u32,
    out_f32: u32,
    pad0: u32 = 0,
};

pub const MetalKernels = struct {
    // HI2 v6
    fwht_quant_i8: hal.KernelDesc,
    v6_gemv_a8: hal.KernelDesc,
    v6_decode_i8_nosoa: hal.KernelDesc,
    v6_decode_i8_soa: hal.KernelDesc,
    v6_pf_nax_64x32: hal.KernelDesc,
    v6_mul_row_scale: hal.KernelDesc,
    v6_unrot_out_128: hal.KernelDesc,
    // DSV41 mHC
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    mhc_gates: hal.KernelDesc,
    mhc_pre_mix: hal.KernelDesc,
    mhc_combine: hal.KernelDesc,
    mhc_collapse: hal.KernelDesc,
    // DSV41 Sparse MLA
    rope_partial: hal.KernelDesc,
    kv_window_store: hal.KernelDesc,
    compress_pool: hal.KernelDesc,
    indexer_score: hal.KernelDesc,
    indexer_topk: hal.KernelDesc,
    sparse_mla: hal.KernelDesc,
    // DSV41 MoE + LM Head
    router: hal.KernelDesc,
    clamped_swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    dense_bf16_gemv: hal.KernelDesc,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !MetalKernels {
        const v6_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco");
        const mhc_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_mhc.hsaco");
        const mla_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_sparse_mla.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dsv41_moe.hsaco");
        return .{
            .fwht_quant_i8 = try device.getKernel(v6_mod, "hix2_v5_fwht_quant_i8"),
            .v6_gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8"),
            .v6_decode_i8_nosoa = try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_nosoa"),
            .v6_decode_i8_soa = try device.getKernel(v6_mod, "hix2_v6_decode_to_i8_soa"),
            .v6_pf_nax_64x32 = try device.getKernel(v6_mod, "hix2_v6_pf_nax_64x32"),
            .v6_mul_row_scale = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale"),
            .v6_unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128"),
            .embed_gather = try device.getKernel(mhc_mod, "hix2_ds41_embed_gather"),
            .rmsnorm = try device.getKernel(mhc_mod, "hix2_ds41_rmsnorm"),
            .mhc_gates = try device.getKernel(mhc_mod, "hix2_ds41_mhc_gates"),
            .mhc_pre_mix = try device.getKernel(mhc_mod, "hix2_ds41_mhc_pre_mix"),
            .mhc_combine = try device.getKernel(mhc_mod, "hix2_ds41_mhc_combine"),
            .mhc_collapse = try device.getKernel(mhc_mod, "hix2_ds41_mhc_collapse"),
            .rope_partial = try device.getKernel(mla_mod, "hix2_ds41_rope_partial"),
            .kv_window_store = try device.getKernel(mla_mod, "hix2_ds41_kv_window_store"),
            .compress_pool = try device.getKernel(mla_mod, "hix2_ds41_compress_pool"),
            .indexer_score = try device.getKernel(mla_mod, "hix2_ds41_indexer_score"),
            .indexer_topk = try device.getKernel(mla_mod, "hix2_ds41_indexer_topk"),
            .sparse_mla = try device.getKernel(mla_mod, "hix2_ds41_sparse_mla"),
            .router = try device.getKernel(moe_mod, "hix2_ds41_router"),
            .clamped_swiglu = try device.getKernel(moe_mod, "hix2_ds41_clamped_swiglu"),
            .moe_accum = try device.getKernel(moe_mod, "hix2_ds41_moe_accum"),
            .dense_bf16_gemv = try device.getKernel(moe_mod, "hix2_ds41_dense_bf16_gemv"),
        };
    }
};

const Ctx = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const MetalKernels,
    arena: *arena_mod.VramArena,
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 10_000_000_000);
}

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn bf16ToF64(b: u16) f64 {
    const u: u32 = @as(u32, b) << 16;
    return @floatCast(@as(f32, @bitCast(u)));
}

fn fillDetBf16(buf: []u16, seed: u32, scale: f32) void {
    var rng = seed;
    for (buf) |*v| {
        const r: i32 = @as(i32, @intCast(xs32(&rng) % 199)) - 99;
        v.* = f32ToBf16(@as(f32, @floatFromInt(r)) * scale);
    }
}

fn fillDetF32(buf: []f32, seed: u32, scale: f32) void {
    var rng = seed;
    for (buf) |*v| {
        const r: i32 = @as(i32, @intCast(xs32(&rng) % 199)) - 99;
        v.* = @as(f32, @floatFromInt(r)) * scale;
    }
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, rel_tol: f64) !void {
    if (st.exceedsRel(rel_tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.4} max_abs={e:.4} (tol={e:.2})\n", .{
            name, st.rel_l2, st.max_abs, rel_tol,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.4} max_abs={e:.4}\n", .{ name, st.rel_l2, st.max_abs });
}

const SynthV6 = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    tile_off: []u32,
    tile_cid: []u8,
    row_scale: []f32,
    blk_scale: ?[]u16,
    blob: []align(64) u8,

    fn deinit(self: *SynthV6) void {
        if (self.blk_scale) |bs| self.allocator.free(bs);
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_cid);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.blob);
    }
};

fn buildSynthV6(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    rot_out: u16,
    outer_svh: bool,
    blk_k: u32,
    seed: u32,
) !SynthV6 {
    var rng = seed;
    const n_rt = r_total / hi2_v6.TILE_H_V6;
    const n_kt = k_cols / hi2_v6.TILE_W_V6;
    const n_tiles = @as(usize, n_rt) * n_kt;

    const tile_cid = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_cid);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);

    var cur_w: u32 = 0;
    for (0..n_tiles) |ti| {
        const cid = cid_pattern[ti % cid_pattern.len];
        tile_cid[ti] = cid;
        tile_off[ti] = cur_w;
        cur_w += (try hi2_v6.codeSpec(cid)).n_words;
    }
    tile_off[n_tiles] = cur_w;

    const codes = try allocator.alloc(u32, cur_w);
    errdefer allocator.free(codes);
    for (0..n_tiles) |ti| {
        const cid = tile_cid[ti];
        const w0 = tile_off[ti];
        const w1 = tile_off[ti + 1];
        if (cid == hi2_v6.PLAIN8_CODE_ID) {
            for (w0..w1) |wi| {
                var pw: u32 = 0;
                for (0..4) |bi| {
                    const sv: i8 = @intCast(@as(i32, @intCast(xs32(&rng) % 121)) - 60);
                    pw |= @as(u32, @as(u8, @bitCast(sv))) << @intCast(bi * 8);
                }
                codes[wi] = pw;
            }
        } else {
            for (w0..w1) |wi| codes[wi] = xs32(&rng);
        }
    }

    const row_scale = try allocator.alloc(f32, r_total);
    errdefer allocator.free(row_scale);
    for (row_scale, 0..) |*rs, ri| {
        const mag = @as(f32, @floatFromInt((xs32(&rng) % 70) + 15)) * 0.0005;
        rs.* = if ((ri & 1) == 1) -mag else mag;
    }

    const blk_scale_opt: ?[]u16 = if (blk_k > 0) blk: {
        const n_blk = k_cols / blk_k;
        const bs = try allocator.alloc(u16, @as(usize, r_total) * n_blk);
        for (bs) |*v| v.* = @bitCast(@as(f16, @floatCast(0.35 + 0.15 * @as(f64, @floatFromInt(xs32(&rng) % 9)))));
        break :blk bs;
    } else null;
    errdefer if (blk_scale_opt) |bs| allocator.free(bs);

    const blob = try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = 1,
        .r_slice = r_total,
        .k_pad = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = hi2_v6.SEED_COL,
        .row_seed = hi2_v6.SEED_ROW_V6,
        .blk_scale = blk_scale_opt,
        .blk_k = blk_k,
    });
    errdefer allocator.free(blob);

    return .{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_cid = tile_cid,
        .row_scale = row_scale,
        .blk_scale = blk_scale_opt,
        .blob = blob,
    };
}

fn testHi2V6Case(
    c: Ctx,
    label: []const u8,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    rot_out: u16,
    outer_svh: bool,
    blk_k: u32,
    is_prefill_nax: bool,
    out: anytype,
) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    var synth = try buildSynthV6(c.allocator, r_total, k_cols, cid_pattern, rot_out, outer_svh, blk_k, 0xA1B2_0001 ^ r_total ^ m_tokens);
    defer synth.deinit();

    const blob_dev = try c.arena.allocUpload(c.device, synth.blob, 256);
    var desc_host: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, &desc_host);
    const desc_dev = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&desc_host), 128);

    const x_f16 = try c.allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer c.allocator.free(x_f16);
    util.common.fillDetF16(x_f16, 0x7171_2222 ^ m_tokens ^ r_total, 0.01);
    const x_f32 = try c.allocator.alloc(f32, x_f16.len);
    defer c.allocator.free(x_f32);
    for (x_f16, x_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));

    const x_dev = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try c.arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const x_sc_dev = try c.arena.alloc(@as(usize, m_tokens) * 4, 128);
    const out_dev = try c.arena.alloc(@as(usize, m_tokens) * r_total * 4, 256);

    try launch(c, c.k.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = k_cols,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    });

    const d6 = desc_host[0];
    const is_soa = (d6.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
    const apply_rs = (d6.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) != 0;

    if (is_prefill_nax) {
        const w_i8_dev = try c.arena.alloc(@as(usize, r_total) * k_cols, 256);
        const n_rt = r_total / 16;
        const n_kt = k_cols / 16;
        const n_tiles = n_rt * n_kt;
        try launch(c, if (is_soa) c.k.v6_decode_i8_soa else c.k.v6_decode_i8_nosoa, .{ (n_tiles + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2V6DecodeToI8Args{
            .desc_va = desc_dev.va,
            .out_i8_va = w_i8_dev.va,
            .r0 = 0,
            .ns = r_total,
            .n_kt = n_kt,
            ._pad = 0,
        });
        const pf_flags: u32 = abi.HIX2_V6_PF_FLAG_OUT_F32 | (if (apply_rs) abi.HIX2_V6_PF_FLAG_APPLY_RS else 0);
        try launch(c, c.k.v6_pf_nax_64x32, .{ (r_total + 31) / 32, (m_tokens + 63) / 64, 1 }, .{ 128, 1, 1 }, abi.Hix2V6PfDot4Args{
            .x_q_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .w_i8_va = w_i8_dev.va,
            .blk_scale_va = d6.blk_scale_va,
            .row_scale_va = d6.row_scale_va,
            .out_va = out_dev.va,
            .M = m_tokens,
            .ns = r_total,
            .K = k_cols,
            .out_stride = r_total,
            .blk_k = d6.blk_k,
            .n_blk = if (d6.blk_k > 0) k_cols / d6.blk_k else 0,
            .flags = pf_flags,
            .split_k = 1,
        });
    } else {
        try launch(c, c.k.v6_gemv_a8, .{ (r_total + 15) / 16, m_tokens, 1 }, .{ 64, 1, 1 }, abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = desc_dev.va,
            .router_ids_va = 0,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .out_stride = r_total,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 1,
            .use_slc = 0,
        });
    }

    if (rot_out > 1) {
        const tiles_total = m_tokens * (r_total / 128);
        try launch(c, c.k.v6_unrot_out_128, .{ (tiles_total + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, Hix2V6UnrotOut128ArgsMetal{
            .in_va = out_dev.va,
            .out_va = out_dev.va,
            .row_scale_va = if (outer_svh) d6.row_scale_va else 0,
            .m_tokens = m_tokens,
            .n_cols = r_total,
            .row_off = 0,
            .seed = hi2_v6.SEED_ROW_V6,
            .is_f32 = 1,
            .out_stride = r_total,
        });
    }

    const ref_f64 = try hi2_v6.evalLinearV6A8SimF64(
        c.allocator,
        x_f32,
        synth.codes,
        synth.tile_off,
        synth.tile_cid,
        synth.row_scale,
        m_tokens,
        r_total,
        k_cols,
        .{
            .rot_in = 128,
            .rot_out = rot_out,
            .outer_svh = outer_svh,
            .col_seed = hi2_v6.SEED_COL,
            .row_seed = hi2_v6.SEED_ROW_V6,
            .blk_scale = synth.blk_scale,
            .blk_k = blk_k,
        },
    );
    defer c.allocator.free(ref_f64);

    const got = try c.allocator.alloc(f32, ref_f64.len);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_dev);
    const ref_f32 = try c.allocator.alloc(f32, ref_f64.len);
    defer c.allocator.free(ref_f32);
    for (ref_f64, ref_f32) |v, *dst| dst.* = @floatCast(v);
    try report(out, label, util.common.compareF32(got, ref_f32), 2e-3);
}

fn testMhcAndNorm(c: Ctx, out: anytype) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    const M = 2;
    const H = 512;
    const eps: f32 = 1e-20;
    const hc_eps: f32 = 1e-6;
    const sinkhorn_iters: u32 = 20;

    // 1. RMSNorm with BF16 weights + eps=1e-20
    const x_rms = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(x_rms);
    const w_bf16 = try c.allocator.alloc(u16, H);
    defer c.allocator.free(w_bf16);
    util.common.fillDetF16(x_rms, 101, 0.05);
    fillDetBf16(w_bf16, 102, 0.02);

    const xr_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_rms), 128);
    const wb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_bf16), 128);
    const or_d = try c.arena.alloc(M * H * 2, 128);
    try launch(c, c.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RmsNormArgs{
        .x_va = xr_d.va,
        .w_va = wb_d.va,
        .out_va = or_d.va,
        .m_tokens = M,
        .hidden = H,
        .in_stride = H,
        .out_stride = H,
        .w_is_bf16 = 1,
        .in_is_f32 = 0,
        .out_is_f32 = 0,
        .eps = eps,
    });
    const got_rms = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got_rms);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_rms), or_d);
    const ref_rms = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref_rms);
    for (0..M) |m| {
        var sq: f64 = 0;
        for (0..H) |h| {
            const v = util.common.f16BitsToF64(x_rms[m * H + h]);
            sq += v * v;
        }
        const inv = 1.0 / @sqrt(sq / @as(f64, H) + @as(f64, eps));
        for (0..H) |h| ref_rms[m * H + h] = util.common.f16BitsToF64(x_rms[m * H + h]) * inv * bf16ToF64(w_bf16[h]);
    }
    try report(out, "dsv41_rmsnorm_bf16", util.common.compareF16VsF64(got_rms, ref_rms), 2e-3);

    // 2. Delayed mHC gates + pre_mix + combine + collapse
    const res = try c.allocator.alloc(u16, M * 4 * H);
    defer c.allocator.free(res);
    const fn_w = try c.allocator.alloc(f32, 24 * 4 * H);
    defer c.allocator.free(fn_w);
    const base_w = try c.allocator.alloc(f32, 24);
    defer c.allocator.free(base_w);
    const scale_w = [_]f32{ 0.12, 0.15, 0.08 };
    const delta = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(delta);

    util.common.fillDetF16(res, 201, 0.03);
    fillDetF32(fn_w, 202, 0.002);
    fillDetF32(base_w, 203, 0.01);
    util.common.fillDetF16(delta, 204, 0.04);

    const res_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(res), 256);
    const fn_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(fn_w), 256);
    const base_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(base_w), 128);
    const sc_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&scale_w), 128);
    const gates_d = try c.arena.alloc(M * 24 * 4, 128);
    const delta_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(delta), 128);
    const pre_d = try c.arena.alloc(M * H * 2, 128);

    try launch(c, c.k.mhc_gates, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcGatesArgs{
        .res_va = res_d.va,
        .fn_va = fn_d.va,
        .base_va = base_d.va,
        .scale_va = sc_d.va,
        .out_gates_va = gates_d.va,
        .m_tokens = M,
        .hidden = H,
        .sinkhorn_iters = sinkhorn_iters,
        .pad0 = 0,
        .hc_eps = hc_eps,
        .rms_eps = eps,
    });

    const got_gates = try c.allocator.alloc(f32, M * 24);
    defer c.allocator.free(got_gates);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_gates), gates_d);

    // CPU f64 reference for gates + combine
    const ref_gates = try c.allocator.alloc(f32, M * 24);
    defer c.allocator.free(ref_gates);
    const ref_res = try c.allocator.alloc(f64, M * 4 * H);
    defer c.allocator.free(ref_res);
    for (0..M) |m| {
        const rm = res[m * 4 * H ..][0 .. 4 * H];
        var sq: f64 = 0;
        for (rm) |hv| {
            const v = util.common.f16BitsToF64(hv);
            sq += v * v;
        }
        const r_inv = 1.0 / @sqrt(sq / @as(f64, 4 * H) + @as(f64, eps));
        var proj: [24]f64 = undefined;
        for (0..24) |r| {
            var d: f64 = 0;
            for (0..4 * H) |k| d += util.common.f16BitsToF64(rm[k]) * @as(f64, fn_w[r * 4 * H + k]);
            proj[r] = d;
        }
        var gm: [24]f64 = undefined;
        for (0..4) |i| {
            const x0 = proj[i] * r_inv * @as(f64, scale_w[0]) + @as(f64, base_w[i]);
            gm[i] = 1.0 / (1.0 + @exp(-x0)) + @as(f64, hc_eps);
            const x1 = proj[i + 4] * r_inv * @as(f64, scale_w[1]) + @as(f64, base_w[i + 4]);
            gm[i + 4] = 2.0 / (1.0 + @exp(-x1));
        }
        for (0..4) |i| {
            var hi: f64 = -std.math.inf(f64);
            for (0..4) |j| {
                const at = i * 4 + j;
                gm[8 + at] = proj[at + 8] * r_inv * @as(f64, scale_w[2]) + @as(f64, base_w[at + 8]);
                hi = @max(hi, gm[8 + at]);
            }
            var den: f64 = 0;
            for (0..4) |j| {
                gm[8 + i * 4 + j] = @exp(gm[8 + i * 4 + j] - hi);
                den += gm[8 + i * 4 + j];
            }
            for (0..4) |j| gm[8 + i * 4 + j] = gm[8 + i * 4 + j] / den + @as(f64, hc_eps);
        }
        for (0..sinkhorn_iters) |it| {
            if (it != 0) for (0..4) |i| {
                const den = (gm[8 + i * 4] + gm[8 + i * 4 + 2]) + (gm[8 + i * 4 + 1] + gm[8 + i * 4 + 3]) + @as(f64, hc_eps);
                for (0..4) |j| gm[8 + i * 4 + j] /= den;
            };
            for (0..4) |j| {
                const den = (gm[8 + j] + gm[8 + 8 + j]) + (gm[8 + 4 + j] + gm[8 + 12 + j]) + @as(f64, hc_eps);
                for (0..4) |i| gm[8 + i * 4 + j] /= den;
            }
        }
        for (0..24) |k| ref_gates[m * 24 + k] = @floatCast(gm[k]);
        for (0..H) |d| {
            const dv = util.common.f16BitsToF64(delta[m * H + d]);
            for (0..4) |j| {
                var acc = gm[4 + j] * dv;
                for (0..4) |i| acc += gm[8 + i * 4 + j] * util.common.f16BitsToF64(rm[i * H + d]);
                ref_res[(m * 4 + j) * H + d] = acc;
            }
        }
    }
    try report(out, "dsv41_mhc_gates_sinkhorn20", util.common.compareF32(got_gates, ref_gates), 1e-4);

    try launch(c, c.k.mhc_combine, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcCombineArgs{
        .res_va = res_d.va,
        .delta_va = delta_d.va,
        .gates_va = gates_d.va,
        .m_tokens = M,
        .hidden = H,
    });
    const got_res = try c.allocator.alloc(u16, M * 4 * H);
    defer c.allocator.free(got_res);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_res), res_d);
    try report(out, "dsv41_mhc_combine_col", util.common.compareF16VsF64(got_res, ref_res), 2e-3);

    try launch(c, c.k.mhc_pre_mix, .{ M, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41MhcPreMixArgs{
        .res_va = res_d.va,
        .prev_gates_va = gates_d.va,
        .out_va = pre_d.va,
        .m_tokens = M,
        .hidden = H,
        .has_prev = 1,
        .pad0 = 0,
    });
    const got_pre = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got_pre);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_pre), pre_d);
    const ref_pre = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref_pre);
    for (0..M) |m| {
        for (0..H) |d| {
            var s: f64 = 0;
            for (0..4) |i| s += @as(f64, ref_gates[m * 24 + i]) * util.common.f16BitsToF64(got_res[(m * 4 + i) * H + d]);
            ref_pre[m * H + d] = s;
        }
    }
    try report(out, "dsv41_mhc_pre_mix", util.common.compareF16VsF64(got_pre, ref_pre), 2e-3);
}

fn testSparseMlaOps(c: Ctx, out: anytype) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    // 1. Tail Partial YARN RoPE + Inverse Roundtrip
    const M: u32 = 2;
    const NH: u32 = 64;
    const HD: u32 = 512;
    const x_q = try c.allocator.alloc(u16, M * NH * HD);
    defer c.allocator.free(x_q);
    util.common.fillDetF16(x_q, 301, 0.02);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x_q), 256);

    const rope_fwd = abi.Hix2Ds41RopeArgs{
        .x_va = q_d.va,
        .m_tokens = M,
        .n_heads = NH,
        .head_dim = HD,
        .rope_dim = 64,
        .start_pos = 1337,
        .pos_stride = 1,
        .inverse = 0,
        .compressed = 1,
        .orig_max_pos = 65536,
        .theta = 160000.0,
        .factor = 16.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .pad0 = 0,
    };
    try launch(c, c.k.rope_partial, .{ NH, M, 1 }, .{ 32, 1, 1 }, rope_fwd);
    var rope_inv = rope_fwd;
    rope_inv.inverse = 1;
    try launch(c, c.k.rope_partial, .{ NH, M, 1 }, .{ 32, 1, 1 }, rope_inv);
    const got_q = try c.allocator.alloc(u16, x_q.len);
    defer c.allocator.free(got_q);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_q), q_d);
    const ref_q = try c.allocator.alloc(f64, x_q.len);
    defer c.allocator.free(ref_q);
    for (x_q, ref_q) |v, *dst| dst.* = util.common.f16BitsToF64(v);
    try report(out, "dsv41_rope_partial_yarn_roundtrip", util.common.compareF16VsF64(got_q, ref_q), 4e-3);

    // 2. Indexer score + TopK (32 heads x 128 dim, kv_len=1536, topk=512)
    const KV_LEN: u32 = 1536;
    const IDX_H: u32 = 32;
    const IDX_D: u32 = 128;
    const TOPK: u32 = 512;
    const q_idx = try c.allocator.alloc(u16, IDX_H * IDX_D);
    defer c.allocator.free(q_idx);
    const w_idx = try c.allocator.alloc(u16, IDX_H);
    defer c.allocator.free(w_idx);
    const k_idx = try c.allocator.alloc(u16, KV_LEN * IDX_D);
    defer c.allocator.free(k_idx);
    util.common.fillDetF16(q_idx, 401, 0.04);
    util.common.fillDetF16(w_idx, 402, 0.1);
    util.common.fillDetF16(k_idx, 403, 0.04);

    const qi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_idx), 256);
    const wi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w_idx), 128);
    const ki_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k_idx), 256);
    const sc_d = try c.arena.alloc(KV_LEN * 4, 256);
    const top_d = try c.arena.alloc(TOPK * 4, 256);
    const cand_d = try c.arena.alloc(KV_LEN, 256);

    const w_scale: f32 = 1.0 / 64.0;
    try launch(c, c.k.indexer_score, .{ KV_LEN, 1, 1 }, .{ 32, 1, 1 }, abi.Hix2Ds41IndexerScoreArgs{
        .q_idx_va = qi_d.va,
        .weights_va = wi_d.va,
        .k_idx_va = ki_d.va,
        .cand_mask_va = 0,
        .out_scores_va = sc_d.va,
        .m_tokens = 1,
        .kv_len = KV_LEN,
        .max_kv_stride = KV_LEN,
        .n_heads = IDX_H,
        .head_dim = IDX_D,
        .use_cand_mask = 0,
        .start_pos = 0,
        .ratio = 0,
        .weight_scale = w_scale,
        .pad0 = 0,
    });
    const got_sc = try c.allocator.alloc(f32, KV_LEN);
    defer c.allocator.free(got_sc);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sc), sc_d);

    const ref_sc = try c.allocator.alloc(f32, KV_LEN);
    defer c.allocator.free(ref_sc);
    for (0..KV_LEN) |row| {
        var total: f64 = 0;
        for (0..IDX_H) |h| {
            var d: f64 = 0;
            for (0..IDX_D) |c_i| d += util.common.f16BitsToF64(k_idx[row * IDX_D + c_i]) * util.common.f16BitsToF64(q_idx[h * IDX_D + c_i]);
            total += @max(d, 0.0) * (util.common.f16BitsToF64(w_idx[h]) * @as(f64, w_scale));
        }
        ref_sc[row] = @floatCast(total);
    }
    try report(out, "dsv41_indexer_score", util.common.compareF32(got_sc, ref_sc), 2e-3);

    try launch(c, c.k.indexer_topk, .{ 1, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41IndexerTopkArgs{
        .scores_va = sc_d.va,
        .out_indices_va = top_d.va,
        .out_cand_va = cand_d.va,
        .m_tokens = 1,
        .score_stride = KV_LEN,
        .start_pos = 0,
        .ratio = 0,
        .fixed_kv_len = KV_LEN,
        .topk = TOPK,
        .candidate_blocks = 100,
        .block_size = 8,
    });
    const got_top = try c.allocator.alloc(i32, TOPK);
    defer c.allocator.free(got_top);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_top), top_d);
    for (1..TOPK) |i| {
        if (got_top[i] <= got_top[i - 1]) return error.VerificationFailed;
    }
    try out.print("[PASS] dsv41_indexer_topk: sorted top-{d} valid (first={d}, last={d})\n", .{
        TOPK, got_top[0], got_top[TOPK - 1],
    });

    // 3. Sparse MLA Attention (causal SWA window + compressed selected rows + attn_sink)
    const SWA_POS: u32 = 140;
    const SEL_K: u32 = 32;
    const q_mla = try c.allocator.alloc(u16, NH * HD);
    defer c.allocator.free(q_mla);
    const win_kv = try c.allocator.alloc(u16, 128 * HD);
    defer c.allocator.free(win_kv);
    const main_kv = try c.allocator.alloc(u16, 64 * HD);
    defer c.allocator.free(main_kv);
    const sink = try c.allocator.alloc(f32, NH);
    defer c.allocator.free(sink);
    const sel_rows = try c.allocator.alloc(i32, SEL_K);
    defer c.allocator.free(sel_rows);

    util.common.fillDetF16(q_mla, 501, 0.05);
    util.common.fillDetF16(win_kv, 502, 0.04);
    util.common.fillDetF16(main_kv, 503, 0.04);
    fillDetF32(sink, 504, 0.05);
    for (sel_rows, 0..) |*sr, i| sr.* = @intCast(i * 2);

    const qm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q_mla), 256);
    const wm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(win_kv), 256);
    const mm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(main_kv), 256);
    const sm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sel_rows), 128);
    const sk_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(sink), 128);
    const om_d = try c.arena.alloc(NH * HD * 2, 256);

    const mla_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HD)));
    try launch(c, c.k.sparse_mla, .{ NH, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Ds41SparseMlaArgs{
        .q_va = qm_d.va,
        .window_va = wm_d.va,
        .recent_kv_va = 0,
        .main_kv_va = mm_d.va,
        .selected_va = sm_d.va,
        .sink_va = sk_d.va,
        .out_va = om_d.va,
        .m_tokens = 1,
        .start_pos = SWA_POS,
        .n_heads = NH,
        .head_dim = HD,
        .window_cap = 128,
        .ratio = 2,
        .selected_k = SEL_K,
        .selected_stride = SEL_K,
        .prefill_kv_len = 0,
        .scale = mla_scale,
    });
    const got_mla = try c.allocator.alloc(u16, NH * HD);
    defer c.allocator.free(got_mla);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_mla), om_d);

    const ref_mla = try c.allocator.alloc(f64, NH * HD);
    defer c.allocator.free(ref_mla);
    for (0..NH) |h| {
        const qh = q_mla[h * HD ..][0..HD];
        var probs: [128 + SEL_K]f64 = undefined;
        var hi: f64 = -std.math.inf(f64);
        const total = 128 + SEL_K;
        for (0..total) |ki| {
            const key_row = if (ki < 128) blk: {
                const kpos = SWA_POS + 1 - 128 + ki;
                break :blk win_kv[(kpos % 128) * HD ..][0..HD];
            } else main_kv[@as(usize, @intCast(sel_rows[ki - 128])) * HD ..][0..HD];
            var dot: f64 = 0;
            for (0..HD) |d| dot += util.common.f16BitsToF64(qh[d]) * util.common.f16BitsToF64(key_row[d]);
            probs[ki] = dot * @as(f64, mla_scale);
            hi = @max(hi, probs[ki]);
        }
        var denom: f64 = @exp(@as(f64, sink[h]) - hi);
        for (0..total) |ki| {
            probs[ki] = @exp(probs[ki] - hi);
            denom += probs[ki];
        }
        for (0..HD) |d| {
            var acc: f64 = 0;
            for (0..total) |ki| {
                const key_row = if (ki < 128) blk: {
                    const kpos = SWA_POS + 1 - 128 + ki;
                    break :blk win_kv[(kpos % 128) * HD ..][0..HD];
                } else main_kv[@as(usize, @intCast(sel_rows[ki - 128])) * HD ..][0..HD];
                acc += probs[ki] * util.common.f16BitsToF64(key_row[d]);
            }
            ref_mla[h * HD + d] = acc / denom;
        }
    }
    try report(out, "dsv41_sparse_mla_swa_plus_sink", util.common.compareF16VsF64(got_mla, ref_mla), 2e-3);
}

fn testMoeOps(c: Ctx, out: anytype) !void {
    const saved = c.arena.mark();
    defer c.arena.reset(saved);

    // 1. Router (384 experts, top_k=6, sqrtsoftplus + bias + norm_topk_prob)
    const M: u32 = 2;
    const H: u32 = 512;
    const NE: u32 = 384;
    const TK: u32 = 6;
    const xr = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(xr);
    const gw = try c.allocator.alloc(u16, NE * H);
    defer c.allocator.free(gw);
    const gb = try c.allocator.alloc(f32, NE);
    defer c.allocator.free(gb);

    util.common.fillDetF16(xr, 601, 0.03);
    fillDetBf16(gw, 602, 0.02);
    fillDetF32(gb, 603, 0.01);

    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(xr), 128);
    const gw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gw), 256);
    const gb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gb), 128);
    const eids_d = try c.arena.alloc(M * TK * 4, 128);
    const w_d = try c.arena.alloc(M * TK * 4, 128);

    try launch(c, c.k.router, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41RouterArgs{
        .x_va = x_d.va,
        .gate_w_va = gw_d.va,
        .gate_bias_va = gb_d.va,
        .out_eids_va = eids_d.va,
        .out_weights_va = w_d.va,
        .m_tokens = M,
        .hidden = H,
        .n_experts = NE,
        .top_k = TK,
        .w_is_bf16 = 1,
        .scoring_sqrtsoftplus = 1,
        .norm_topk_prob = 1,
        .routed_scaling_factor = 1.5,
    });
    const got_e = try c.allocator.alloc(i32, M * TK);
    defer c.allocator.free(got_e);
    const got_w = try c.allocator.alloc(f32, M * TK);
    defer c.allocator.free(got_w);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_e), eids_d);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_w), w_d);

    const ref_w = try c.allocator.alloc(f32, M * TK);
    defer c.allocator.free(ref_w);
    var sc_cpu: [NE]f64 = undefined;
    var ch_cpu: [NE]f64 = undefined;
    var used: [NE]bool = undefined;
    for (0..M) |m| {
        for (0..NE) |e| {
            var dot: f64 = 0;
            for (0..H) |k| dot += util.common.f16BitsToF64(xr[m * H + k]) * bf16ToF64(gw[e * H + k]);
            const sp = if (dot > 20.0) dot else @log(1.0 + @exp(dot));
            sc_cpu[e] = @sqrt(@max(sp, 1e-30));
            ch_cpu[e] = sc_cpu[e] + @as(f64, gb[e]);
            used[e] = false;
        }
        var sum: f64 = 0;
        for (0..TK) |s| {
            var best: usize = 0;
            while (used[best]) best += 1;
            for (best + 1..NE) |e| {
                if (!used[e] and ch_cpu[e] > ch_cpu[best]) best = e;
            }
            used[best] = true;
            if (@as(usize, @intCast(got_e[m * TK + s])) != best) return error.VerificationFailed;
            ref_w[m * TK + s] = @floatCast(sc_cpu[best]);
            sum += sc_cpu[best];
        }
        for (0..TK) |s| ref_w[m * TK + s] = @floatCast(@as(f64, ref_w[m * TK + s]) * (1.5 / sum));
    }
    try report(out, "dsv41_router_384_top6", util.common.compareF32(got_w, ref_w), 2e-3);

    // 2. Clamped SwiGLU (limit=10.0) + BF16 GEMV
    const I: u32 = 2304;
    const g_in = try c.allocator.alloc(u16, M * I);
    defer c.allocator.free(g_in);
    const u_in = try c.allocator.alloc(u16, M * I);
    defer c.allocator.free(u_in);
    util.common.fillDetF16(g_in, 701, 0.25);
    util.common.fillDetF16(u_in, 702, 0.25);
    g_in[0] = @bitCast(@as(f16, 15.0));
    u_in[0] = @bitCast(@as(f16, -14.0));

    const gi_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(g_in), 128);
    const ui_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(u_in), 128);
    const sw_d = try c.arena.alloc(M * I * 2, 128);
    try launch(c, c.k.clamped_swiglu, .{ (M * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Ds41ClampedSwigluArgs{
        .gate_va = gi_d.va,
        .up_va = ui_d.va,
        .out_va = sw_d.va,
        .n_rows = M,
        .inter_dim = I,
        .in_stride = I,
        .out_stride = I,
        .limit = 10.0,
        .pad0 = 0,
    });
    const got_sw = try c.allocator.alloc(u16, M * I);
    defer c.allocator.free(got_sw);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got_sw), sw_d);
    const ref_sw = try c.allocator.alloc(f64, M * I);
    defer c.allocator.free(ref_sw);
    for (g_in, u_in, ref_sw) |gv, uv, *dst| {
        const gf = @min(util.common.f16BitsToF64(gv), 10.0);
        const uf = std.math.clamp(util.common.f16BitsToF64(uv), -10.0, 10.0);
        dst.* = (gf / (1.0 + @exp(-gf))) * uf;
    }
    try report(out, "dsv41_clamped_swiglu_10", util.common.compareF16VsF64(got_sw, ref_sw), 2e-3);
}

pub fn runTestDeepSeek41(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try MetalKernels.load(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 128 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const c = Ctx{ .allocator = allocator, .io = io, .device = device, .q = q, .sig = sig, .k = &k, .arena = &arena };
    const mix_cids = [_]u8{ 9, 10, 18, 20, 23, 25, 27, 13, 29 };
    const dsv41_cids = [_]u8{ 1, 2, 5, 6, 17, 23, 33, 38 };

    try testHi2V6Case(c, "hi2v6_metal_gemv_cid20_soa", 1, 256, 512, &.{20}, 1, true, 0, false, out);
    try testHi2V6Case(c, "hi2v6_metal_gemv_mixed_aos", 1, 256, 512, &mix_cids, 1, true, 0, false, out);
    for (dsv41_cids) |cid| {
        var name_buf: [64]u8 = undefined;
        const cname = try std.fmt.bufPrint(&name_buf, "hi2v6_metal_gemv_cid{d}", .{cid});
        try testHi2V6Case(c, cname, 1, 128, 256, &.{cid}, 1, true, 0, false, out);
    }
    try testHi2V6Case(c, "hi2v6_metal_gemv_dsv41_aos", 1, 256, 512, &dsv41_cids, 1, true, 0, false, out);
    try testHi2V6Case(c, "hi2v6_metal_gemv_rotout128", 2, 256, 512, &mix_cids, 128, true, 0, false, out);
    try testHi2V6Case(c, "hi2v6_metal_gemv_blk128", 1, 128, 512, &.{18}, 1, true, 128, false, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_cid20", 64, 256, 512, &.{20}, 1, true, 0, true, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_mixed_aos", 64, 256, 512, &mix_cids, 1, true, 0, true, out);
    try testHi2V6Case(c, "hi2v6_metal_pf_nax_dsv41_aos", 64, 256, 512, &dsv41_cids, 1, true, 0, true, out);

    try testMhcAndNorm(c, out);
    try testSparseMlaOps(c, out);
    try testMoeOps(c, out);
    try out.print("[PASS] deepseek41: all HI2 v6.2 + mHC + Sparse MLA + MoE Metal parity tests passed\n", .{});
}

/// Gate 2 standalone 10s microbenchmarks (`hix2 bench deepseek41-kernels --backend metal`).
pub fn runBenchDeepSeek41Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    iters_in: u32,
    out: anytype,
) !void {
    const iters: u32 = if (iters_in > 0) @min(iters_in, 100) else 25;
    const k = try MetalKernels.load(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 512 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const R: u32 = 5120;
    const K: u32 = 5120;
    const M_PF: u32 = 256;
    var synth = try buildSynthV6(allocator, R, K, &.{ 9, 10, 18, 20, 23 }, 1, true, 0, 0xBEEF_1234);
    defer synth.deinit();

    const blob_dev = try arena.allocUpload(device, synth.blob, 256);
    var desc_host: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, &desc_host);
    const desc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_host), 128);

    const x_i8 = try arena.alloc(@as(usize, M_PF) * K, 256);
    const x_sc = try arena.alloc(@as(usize, M_PF) * 4, 128);
    const w_i8 = try arena.alloc(@as(usize, R) * K, 256);
    const out_buf = try arena.alloc(@as(usize, M_PF) * R * 2, 256);

    const d_args = abi.Hix2V5GemvA8Args{
        .x_i8_va = x_i8.va,
        .x_sc_va = x_sc.va,
        .desc_va = desc_dev.va,
        .router_ids_va = 0,
        .out_va = out_buf.va,
        .m_tokens = 1,
        .out_stride = R,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 0,
    };
    for (0..3) |_| {
        try device.submitKernel(q, k.v6_gemv_a8, .{ R / 16, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t0 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernel(q, k.v6_gemv_a8, .{ R / 16, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const gemv_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    const bw_gbs = (@as(f64, @floatFromInt(synth.blob.len)) / 1.0e9) / (gemv_ms * 1.0e-3);

    const dec_args = abi.Hix2V6DecodeToI8Args{ .desc_va = desc_dev.va, .out_i8_va = w_i8.va, .r0 = 0, .ns = R, .n_kt = K / 16, ._pad = 0 };
    const pf_args = abi.Hix2V6PfDot4Args{
        .x_q_va = x_i8.va,
        .x_sc_va = x_sc.va,
        .w_i8_va = w_i8.va,
        .blk_scale_va = 0,
        .row_scale_va = desc_host[0].row_scale_va,
        .out_va = out_buf.va,
        .M = M_PF,
        .ns = R,
        .K = K,
        .out_stride = R,
        .blk_k = 0,
        .n_blk = 0,
        .flags = abi.HIX2_V6_PF_FLAG_APPLY_RS,
        .split_k = 1,
    };
    const dec_grid: [3]u32 = .{ ((R / 16) * (K / 16) + 7) / 8, 1, 1 };
    const pf_grid: [3]u32 = .{ (R + 31) / 32, (M_PF + 63) / 64, 1 };
    for (0..3) |_| {
        try device.submitKernel(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null);
        try device.submitKernel(q, k.v6_pf_nax_64x32, pf_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const t1 = std.Io.Timestamp.now(io, .awake);
    for (0..iters) |_| {
        try device.submitKernel(q, k.v6_decode_i8_nosoa, dec_grid, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dec_args), null);
        try device.submitKernel(q, k.v6_pf_nax_64x32, pf_grid, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pf_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }
    const pf_ms = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / (1.0e6 * @as(f64, @floatFromInt(iters)));
    const tflops = (2.0 * @as(f64, M_PF) * @as(f64, R) * @as(f64, K) / 1.0e12) / (pf_ms * 1.0e-3);

    try out.print(
        "[dsv41-kernel-bench] 5120x5120 mixed-v6.2 (blob={d:.2} MiB): gemv_m1={d:.3} ms ({d:.1} GB/s), twopass_nax_m{d}={d:.3} ms ({d:.2} TFLOP/s)\n",
        .{ @as(f64, @floatFromInt(synth.blob.len)) / (1024.0 * 1024.0), gemv_ms, bw_gbs, M_PF, pf_ms, tflops },
    );
}
