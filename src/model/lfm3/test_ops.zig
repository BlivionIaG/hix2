//! GPU-vs-CPU(f64) self-tests for the shared LFM block kernels (`kernels/hip/lfm3_block.hip`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const q4t = @import("../qwen4/test_ops.zig");

pub const Kernels = struct {
    rmsnorm: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    short_conv: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn: hal.KernelDesc,
};

pub fn loadKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Kernels {
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/lfm3_block.hsaco", .{hsaco_dir});
    const elf = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(elf);
    const mod = try device.loadHsaco(0, elf);
    return .{
        .rmsnorm = try device.getKernel(mod, "hix2_lfm3_rmsnorm_f16"),
        .swiglu = try device.getKernel(mod, "hix2_lfm3_swiglu_f16"),
        .short_conv = try device.getKernel(mod, "hix2_lfm3_short_conv_f16"),
        .qk_prep = try device.getKernel(mod, "hix2_lfm3_qk_prep_f16"),
        .attn = try device.getKernel(mod, "hix2_lfm3_attn_f16"),
    };
}

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Kernels,
    arena: *arena_mod.VramArena,
};

fn h2f(b: u16) f64 {
    return @as(f64, @floatCast(@as(f16, @bitCast(b))));
}

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 5_000_000_000);
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, tol: f64) !void {
    if (st.exceedsRel(tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3} (tol {e:.1})\n", .{ name, st.rel_l2, st.max_abs, tol });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, st.rel_l2, st.max_abs });
}

fn testRmsNorm(c: Ctx, with_resid: bool, out: anytype) !void {
    const M = 3;
    const H = 2048;
    const eps: f32 = 1e-5;
    const x = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(x);
    const w = try c.allocator.alloc(u16, H);
    defer c.allocator.free(w);
    const r = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(r);
    q4t.fillDetF16(x, 11, 0.03);
    q4t.fillSmallF16(w, 12, 1.0, 0.01);
    q4t.fillDetF16(r, 13, 0.02);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const r_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(r), 128);
    const o_d = try c.arena.alloc(M * H * 2, 128);
    try launch(c, c.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3RmsNormArgs{
        .x_va = x_d.va,
        .w_va = w_d.va,
        .resid_va = if (with_resid) r_d.va else 0,
        .out_va = o_d.va,
        .hidden = H,
        .eps = eps,
    });
    const got = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref);
    for (0..M) |t| {
        var sq: f64 = 0;
        for (0..H) |i| sq += h2f(x[t * H + i]) * h2f(x[t * H + i]);
        const inv = 1.0 / @sqrt(sq / H + @as(f64, eps));
        for (0..H) |i| {
            var y = h2f(x[t * H + i]) * inv * h2f(w[i]);
            if (with_resid) y += h2f(r[t * H + i]);
            ref[t * H + i] = y;
        }
    }
    try report(out, if (with_resid) "lfm3_rmsnorm_resid" else "lfm3_rmsnorm", util.common.compareF16VsF64(got, ref), 2e-3);
}

fn testSwiglu(c: Ctx, out: anytype) !void {
    const n = 3 * 7680;
    const a = try c.allocator.alloc(u16, n);
    defer c.allocator.free(a);
    const b = try c.allocator.alloc(u16, n);
    defer c.allocator.free(b);
    q4t.fillDetF16(a, 21, 0.05);
    q4t.fillDetF16(b, 22, 0.04);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const a_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(a), 128);
    const b_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(b), 128);
    const o_d = try c.arena.alloc(n * 2, 128);
    try launch(c, c.k.swiglu, .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3SwigluArgs{
        .a_va = a_d.va,
        .b_va = b_d.va,
        .out_va = o_d.va,
        .n = n,
    });
    const got = try c.allocator.alloc(u16, n);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, n);
    defer c.allocator.free(ref);
    for (0..n) |i| {
        const g = h2f(a[i]);
        ref[i] = g / (1.0 + @exp(-g)) * h2f(b[i]);
    }
    try report(out, "lfm3_swiglu", util.common.compareF16VsF64(got, ref), 2e-3);
}

fn testShortConv(c: Ctx, ksize: u32, hidden: u32, out: anytype) !void {
    const M_pre = 5;
    const M = M_pre + 3;
    const hist = ksize - 1;
    const bcx = try c.allocator.alloc(u16, M * 3 * hidden);
    defer c.allocator.free(bcx);
    const w = try c.allocator.alloc(u16, hidden * ksize);
    defer c.allocator.free(w);
    q4t.fillDetF16(bcx, 31, 0.03);
    q4t.fillDetF16(w, 32, 0.02);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const st_d = try c.arena.alloc(hidden * hist * 2, 128);
    try c.arena.zeroSlice(c.allocator, c.device, st_d);
    const o_d = try c.arena.alloc(M * hidden * 2, 128);
    const chunks = [_][2]u32{ .{ 0, M_pre }, .{ M_pre, 1 }, .{ M_pre + 1, 1 }, .{ M_pre + 2, 1 } };
    for (chunks) |ch| {
        try launch(c, c.k.short_conv, .{ (hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = bcx_d.va + @as(u64, ch[0]) * 3 * hidden * 2,
            .w_va = w_d.va,
            .state_va = st_d.va,
            .out_va = o_d.va + @as(u64, ch[0]) * hidden * 2,
            .hidden = hidden,
            .m_tokens = ch[1],
            .ksize = ksize,
            .update_state = 1,
        });
    }
    const got = try c.allocator.alloc(u16, M * hidden);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, M * hidden);
    defer c.allocator.free(ref);
    for (0..hidden) |ch| {
        for (0..M) |t| {
            var acc: f64 = 0;
            for (0..ksize) |kk| {
                // tap kk multiplies u[t - (ksize-1) + kk]; zero before the sequence start
                const src: i64 = @as(i64, @intCast(t)) - @as(i64, @intCast(hist)) + @as(i64, @intCast(kk));
                if (src < 0) continue;
                const s: usize = @intCast(src);
                const b = h2f(bcx[s * 3 * hidden + ch]);
                const x = h2f(bcx[s * 3 * hidden + 2 * hidden + ch]);
                acc += h2f(w[ch * ksize + kk]) * b * x;
            }
            ref[t * hidden + ch] = h2f(bcx[t * 3 * hidden + hidden + ch]) * acc;
        }
    }
    var nbuf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&nbuf, "lfm3_short_conv k={d} H={d} (prefill 5 + 3 decode)", .{ ksize, hidden });
    try report(out, name, util.common.compareF16VsF64(got, ref), 4e-3);
}

const AttnCfg = struct { n_q: u32, n_kv: u32, hd: u32, rope_angles: u32, window: u32, theta: f32 };

fn testAttention(c: Ctx, cfg: AttnCfg, out: anytype) !void {
    const M_pre = 37;
    const M = M_pre + 3;
    const page: u32 = 16;
    const n_pages: u32 = (M + page - 1) / page;
    const nq: usize = cfg.n_q;
    const nkv: usize = cfg.n_kv;
    const hd: usize = cfg.hd;
    const eps: f32 = 1e-5;

    const q = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(q);
    const k = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(k);
    const v = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(v);
    const gate = try c.allocator.alloc(u16, M * nq);
    defer c.allocator.free(gate);
    const qw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(qw);
    const kw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(kw);
    q4t.fillDetF16(q, 41, 0.04);
    q4t.fillDetF16(k, 42, 0.04);
    q4t.fillDetF16(v, 43, 0.03);
    q4t.fillDetF16(gate, 44, 0.03);
    q4t.fillSmallF16(qw, 45, 1.0, 0.01);
    q4t.fillSmallF16(kw, 46, 1.0, 0.01);
    // scrambled physical pages: logical page i -> table[i]
    var table: [8]i32 = .{ 5, 2, 7, 0, 3, 6, 1, 4 };
    const phys_pages: usize = 8;

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q), 128);
    const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k), 128);
    const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v), 128);
    const g_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gate), 128);
    const qw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qw), 128);
    const kw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kw), 128);
    const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(table[0..n_pages]), 128);
    const qo_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const kc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const vc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const o_d = try c.arena.alloc(M * nq * hd * 2, 128);

    const chunks = [_][2]u32{ .{ 0, M_pre }, .{ M_pre, 1 }, .{ M_pre + 1, 1 }, .{ M_pre + 2, 1 } };
    for (chunks) |ch| {
        const t0: u64 = ch[0];
        try launch(c, c.k.qk_prep, .{ ch[1], cfg.n_q + 2 * cfg.n_kv, 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3QkPrepArgs{
            .q_va = q_d.va + t0 * nq * hd * 2,
            .k_va = k_d.va + t0 * nkv * hd * 2,
            .v_va = v_d.va + t0 * nkv * hd * 2,
            .q_norm_w_va = qw_d.va,
            .k_norm_w_va = kw_d.va,
            .q_out_va = qo_d.va + t0 * nq * hd * 2,
            .k_cache_va = kc_d.va,
            .v_cache_va = vc_d.va,
            .block_table_va = bt_d.va,
            .page_size = page,
            .start_pos = ch[0],
            .n_q = cfg.n_q,
            .n_kv = cfg.n_kv,
            .head_dim = cfg.hd,
            .rope_angles = cfg.rope_angles,
            .rope_theta = cfg.theta,
            .eps = eps,
        });
        try launch(c, c.k.attn, .{ ch[1], cfg.n_q, 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3AttnArgs{
            .q_va = qo_d.va + t0 * nq * hd * 2,
            .k_cache_va = kc_d.va,
            .v_cache_va = vc_d.va,
            .gate_va = g_d.va + t0 * nq * 2,
            .out_va = o_d.va + t0 * nq * hd * 2,
            .block_table_va = bt_d.va,
            .page_size = page,
            .start_pos = ch[0],
            .n_q = cfg.n_q,
            .n_kv = cfg.n_kv,
            .head_dim = cfg.hd,
            .window = cfg.window,
        });
    }
    const got = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);

    // CPU reference (f64): norm -> rope -> attention -> gate
    const qn = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(qn);
    const kn = try c.allocator.alloc(f64, M * nkv * hd);
    defer c.allocator.free(kn);
    const ref = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(ref);
    const half = hd / 2;
    for (0..M) |t| {
        for (0..nq + nkv) |hh| {
            const is_q = hh < nq;
            const src = if (is_q) q[(t * nq + hh) * hd ..][0..hd] else k[(t * nkv + (hh - nq)) * hd ..][0..hd];
            const nw = if (is_q) qw else kw;
            const dst = if (is_q) qn[(t * nq + hh) * hd ..][0..hd] else kn[(t * nkv + (hh - nq)) * hd ..][0..hd];
            var sq: f64 = 0;
            for (src) |s| sq += h2f(s) * h2f(s);
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + @as(f64, eps));
            var tmp: [128]f64 = undefined;
            for (0..hd) |d| tmp[d] = h2f(src[d]) * inv * h2f(nw[d]);
            for (0..hd) |d| {
                const i = if (d < half) d else d - half;
                var cs: f64 = 1;
                var sn: f64 = 0;
                if (i < cfg.rope_angles) {
                    const freq = std.math.pow(f64, @as(f64, cfg.theta), -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd)));
                    cs = @cos(@as(f64, @floatFromInt(t)) * freq);
                    sn = @sin(@as(f64, @floatFromInt(t)) * freq);
                }
                const rot = if (d < half) -tmp[d + half] else tmp[d - half];
                dst[d] = tmp[d] * cs + rot * sn;
            }
        }
    }
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    for (0..M) |t| {
        const lo: usize = if (cfg.window != 0 and t + 1 > cfg.window) t + 1 - cfg.window else 0;
        for (0..nq) |h| {
            const kvh = h / (nq / nkv);
            var scores: [64]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (lo..t + 1) |p| {
                var s: f64 = 0;
                for (0..hd) |d| s += qn[(t * nq + h) * hd + d] * kn[(p * nkv + kvh) * hd + d];
                scores[p - lo] = s * scale;
                mx = @max(mx, scores[p - lo]);
            }
            var l: f64 = 0;
            for (lo..t + 1) |p| {
                scores[p - lo] = @exp(scores[p - lo] - mx);
                l += scores[p - lo];
            }
            const g = 1.0 / (1.0 + @exp(-h2f(gate[t * nq + h])));
            for (0..hd) |d| {
                var acc: f64 = 0;
                for (lo..t + 1) |p| acc += scores[p - lo] * h2f(v[(p * nkv + kvh) * hd + d]);
                ref[(t * nq + h) * hd + d] = acc / l * g;
            }
        }
    }
    var nbuf: [96]u8 = undefined;
    const name = try std.fmt.bufPrint(&nbuf, "lfm3_attention hq={d} hkv={d} hd={d} win={d} (paged, 37+3)", .{ cfg.n_q, cfg.n_kv, cfg.hd, cfg.window });
    try report(out, name, util.common.compareF16VsF64(got, ref), 6e-3);
}

pub fn runTestLfm3Ops(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try loadKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    const c = Ctx{ .allocator = allocator, .device = device, .q = q, .sig = sig, .k = &k, .arena = &arena };
    try testRmsNorm(c, false, out);
    try testRmsNorm(c, true, out);
    try testSwiglu(c, out);
    try testShortConv(c, 7, 2048, out);
    try testShortConv(c, 3, 768, out);
    // backbone full layer: hd 128, partial rope 0.5 -> 32 angles; SWA layer: window 8 (scaled down from 256)
    try testAttention(c, .{ .n_q = 16, .n_kv = 4, .hd = 128, .rope_angles = 32, .window = 0, .theta = 1.0e6 }, out);
    try testAttention(c, .{ .n_q = 16, .n_kv = 4, .hd = 128, .rope_angles = 64, .window = 8, .theta = 1.0e4 }, out);
    // depthformer: hd 32, 32Q/8KV
    try testAttention(c, .{ .n_q = 32, .n_kv = 8, .hd = 32, .rope_angles = 16, .window = 0, .theta = 1.0e6 }, out);
    try out.flush();
}
