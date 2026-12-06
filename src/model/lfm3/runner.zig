//! LFM3-Omni-2B text backbone: weights upload + layer forward on the shared LFM block kernels.
//!
//! One layer = `h += post_norm(op(op_norm(h)))` then `h += post_norm(mlp(ffn_norm(h)))`, where `op` is
//! the gated short conv (13 layers) or gated GQA attention (6 full + 5 sliding-window layers).
//! Projections: batched GEMV for decode-sized batches, the shared tiled `dense_gemm` (fused per input) for prefill.
//! Attention: split-K kernel pair for decode-sized batches, the tiled GQA kernel for prefill (see `launchAttn`).
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const dense_gemm = @import("../dense_gemm.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

pub const Kernels = struct {
    rmsnorm: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    short_conv: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn_split: hal.KernelDesc,
    attn_combine: hal.KernelDesc,
    attn_tiled: hal.KernelDesc,
    dense_gemv: hal.KernelDesc,
    gemm: dense_gemm.Kernels,
};

fn loadModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) !hal.ModuleHandle {
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}.hsaco", .{ hsaco_dir, name });
    const elf = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(elf);
    return try device.loadHsaco(0, elf);
}

pub fn loadKernels(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Kernels {
    const blk = try loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
    const common = try loadModule(allocator, io, device, hsaco_dir, "common_ops");
    const gemm = try loadModule(allocator, io, device, hsaco_dir, "dense_gemm");
    return .{
        .rmsnorm = try device.getKernel(blk, "hix2_lfm3_rmsnorm_f16"),
        .swiglu = try device.getKernel(blk, "hix2_lfm3_swiglu_f16"),
        .short_conv = try device.getKernel(blk, "hix2_lfm3_short_conv_f16"),
        .qk_prep = try device.getKernel(blk, "hix2_lfm3_qk_prep_f16"),
        .attn_split = try device.getKernel(blk, "hix2_lfm3_attn_split_f16"),
        .attn_combine = try device.getKernel(blk, "hix2_lfm3_attn_combine_f16"),
        .attn_tiled = try device.getKernel(blk, "hix2_lfm3_attn_tiled_f16"),
        .dense_gemv = try device.getKernel(common, "hix2_dense_gemv_f16"),
        .gemm = try dense_gemm.Kernels.load(device, gemm),
    };
}

/// Batches at or above this use the tiled GEMM / tiled attention; below it the decode kernels.
pub const prefill_min_m: u32 = 8;

pub const max_attn_splits: u32 = 16;
const attn_split_keys: u32 = 256;

/// Bytes of split-K scratch `launchAttn` may use for a call with `m` tokens.
pub fn attnPartialBytes(m: u32, n_q: u32, head_dim: u32) usize {
    return @as(usize, m) * n_q * max_attn_splits * (head_dim + 2) * 4;
}

/// Attention launch. Prefill-sized batches of head_dim 128 GQA (32 % group == 0) run the tiled kernel; everything
/// else (decode, speculative batches, other head dims) runs split-K + combine on `a.partial_va`
/// (>= `attnPartialBytes`). `a.n_splits` is chosen here from the context length.
pub fn launchAttn(device: hal.DeviceHAL, q: hal.QueueHandle, k: Kernels, args: abi.Hix2Lfm3AttnArgs, sig: ?*hal.Signal) !void {
    var a = args;
    const group = a.n_q / a.n_kv;
    if (a.m_tokens >= prefill_min_m and a.head_dim == 128 and group != 0 and 32 % group == 0) {
        const bq = 32 / group;
        try device.submitKernel(q, k.attn_tiled, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig);
        return;
    }
    const ctx = a.start_pos + a.m_tokens;
    const span = if (a.window != 0) @min(ctx, a.window) else ctx;
    a.n_splits = std.math.clamp((span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
    try device.submitKernel(q, k.attn_split, .{ a.n_splits, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), null);
    try device.submitKernel(q, k.attn_combine, .{ a.m_tokens, a.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a), sig);
}

pub const LayerW = struct {
    op_norm: u64 = 0,
    post_op_norm: u64 = 0,
    ffn_norm: u64 = 0,
    post_ffn_norm: u64 = 0,
    w1: u64 = 0,
    w2: u64 = 0,
    w3: u64 = 0,
    // conv layers
    in_proj: u64 = 0,
    conv_w: u64 = 0,
    out_proj: u64 = 0,
    // attention layers
    q_proj: u64 = 0,
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    o_proj: u64 = 0,
    gate_proj: u64 = 0,
    q_norm: u64 = 0,
    k_norm: u64 = 0,
};

pub const Weights = struct {
    layers: [C.layers]LayerW,
    embed: arena_mod.VramSlice,
    embed_norm: u64,
};

fn upload(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
    expect_elems: usize,
) !arena_mod.VramSlice {
    const e = pack.getEntry(name) orelse {
        std.debug.print("lfm3: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    };
    if (e.dtype != .f16) return error.UnexpectedDType;
    var n: usize = 1;
    for (e.shapeSlice()) |d| n *= d;
    if (n != expect_elems) {
        std.debug.print("lfm3: {s} has {d} elements, expected {d}\n", .{ name, n, expect_elems });
        return error.UnexpectedShape;
    }
    const buf = try pack.readEntryAlloc(allocator, name);
    defer allocator.free(buf);
    return arena.allocUpload(device, buf, 256);
}

pub fn loadWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
) !Weights {
    const H: usize = C.hidden;
    var w: Weights = undefined;
    w.embed = try upload(allocator, device, arena, pack, "model.language_model.embed_tokens.weight", @as(usize, C.vocab_size) * H);
    w.embed_norm = (try upload(allocator, device, arena, pack, "model.language_model.embedding_norm.weight", H)).va;
    var nb: [160]u8 = undefined;
    for (0..C.layers) |i| {
        var l = LayerW{};
        const T = struct {
            fn get(a: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, buf: []u8, idx: usize, suffix: []const u8, n: usize) !u64 {
                const name = try std.fmt.bufPrint(buf, "model.language_model.layers.{d}.{s}", .{ idx, suffix });
                return (try upload(a, d, ar, p, name, n)).va;
            }
        };
        l.op_norm = try T.get(allocator, device, arena, pack, &nb, i, "operator_norm.weight", H);
        l.post_op_norm = try T.get(allocator, device, arena, pack, &nb, i, "post_operator_norm.weight", H);
        l.ffn_norm = try T.get(allocator, device, arena, pack, &nb, i, "ffn_norm.weight", H);
        l.post_ffn_norm = try T.get(allocator, device, arena, pack, &nb, i, "post_ffn_norm.weight", H);
        l.w1 = try T.get(allocator, device, arena, pack, &nb, i, "feed_forward.w1.weight", @as(usize, C.inter) * H);
        l.w3 = try T.get(allocator, device, arena, pack, &nb, i, "feed_forward.w3.weight", @as(usize, C.inter) * H);
        l.w2 = try T.get(allocator, device, arena, pack, &nb, i, "feed_forward.w2.weight", H * @as(usize, C.inter));
        switch (C.kinds[i]) {
            .conv => {
                l.in_proj = try T.get(allocator, device, arena, pack, &nb, i, "conv.in_proj.weight", 3 * H * H);
                l.conv_w = try T.get(allocator, device, arena, pack, &nb, i, "conv.conv.weight", H * C.conv_k);
                l.out_proj = try T.get(allocator, device, arena, pack, &nb, i, "conv.out_proj.weight", H * H);
            },
            .full_attn, .sliding_attn => {
                const qd: usize = @as(usize, C.n_q) * C.head_dim;
                const kd: usize = @as(usize, C.n_kv) * C.head_dim;
                l.q_proj = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.q_proj.weight", qd * H);
                l.k_proj = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.k_proj.weight", kd * H);
                l.v_proj = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.v_proj.weight", kd * H);
                l.o_proj = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.o_proj.weight", H * qd);
                l.gate_proj = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.gate_proj.weight", @as(usize, C.n_q) * H);
                l.q_norm = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.q_norm.weight", C.head_dim);
                l.k_norm = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.k_norm.weight", C.head_dim);
            },
        }
        w.layers[i] = l;
    }
    return w;
}

pub const Observer = struct {
    ctx: *anyopaque,
    /// Called after every layer (the queue is drained first); `h_va` is [m, hidden] f16.
    on_layer: *const fn (ctx: *anyopaque, layer: u32, h_va: u64, m: u32) anyerror!void,
};

pub const page_size: u32 = 256;

pub const Runner = struct {
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Kernels,
    w: Weights,
    max_m: u32,
    attn_partial: u64,
    // activations
    n: u64,
    t1: u64,
    bcx: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    gate: u64,
    qo: u64,
    ao: u64,
    ma: u64,
    mb: u64,
    ms: u64,
    // sequence state
    conv_state: [C.layers]u64,
    k_cache: [C.layers]u64,
    v_cache: [C.layers]u64,
    block_table: u64,
    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: Kernels,
        w: Weights,
        arena: *arena_mod.VramArena,
        max_m: u32,
        max_ctx: u32,
    ) !Runner {
        const H: usize = C.hidden;
        const M: usize = max_m;
        var r: Runner = undefined;
        r.device = device;
        r.q = q;
        r.sig = sig;
        r.k = k;
        r.w = w;
        r.max_m = max_m;
        r.attn_partial = (try arena.alloc(attnPartialBytes(prefill_min_m, C.n_q, C.head_dim), 256)).va;
        r.n = (try arena.alloc(M * H * 2, 256)).va;
        r.t1 = (try arena.alloc(M * H * 2, 256)).va;
        r.bcx = (try arena.alloc(M * 3 * H * 2, 256)).va;
        r.qb = (try arena.alloc(M * H * 2, 256)).va;
        r.kb = (try arena.alloc(M * @as(usize, C.n_kv) * C.head_dim * 2, 256)).va;
        r.vb = (try arena.alloc(M * @as(usize, C.n_kv) * C.head_dim * 2, 256)).va;
        r.gate = (try arena.alloc(M * C.n_q * 2, 256)).va;
        r.qo = (try arena.alloc(M * H * 2, 256)).va;
        r.ao = (try arena.alloc(M * H * 2, 256)).va;
        r.ma = (try arena.alloc(M * C.inter * 2, 256)).va;
        r.mb = (try arena.alloc(M * C.inter * 2, 256)).va;
        r.ms = (try arena.alloc(M * C.inter * 2, 256)).va;
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const kv_bytes = n_pages * page_size * @as(usize, C.n_kv) * C.head_dim * 2;
        for (0..C.layers) |i| {
            r.conv_state[i] = 0;
            r.k_cache[i] = 0;
            r.v_cache[i] = 0;
            switch (C.kinds[i]) {
                .conv => {
                    const s = try arena.alloc(H * (C.conv_k - 1) * 2, 256);
                    try arena.zeroSlice(allocator, device, s);
                    r.conv_state[i] = s.va;
                },
                .full_attn, .sliding_attn => {
                    r.k_cache[i] = (try arena.alloc(kv_bytes, 256)).va;
                    r.v_cache[i] = (try arena.alloc(kv_bytes, 256)).va;
                },
            }
        }
        const bt = try allocator.alloc(i32, n_pages);
        defer allocator.free(bt);
        for (bt, 0..) |*v, i| v.* = @intCast(i);
        r.block_table = (try arena.allocUpload(device, std.mem.sliceAsBytes(bt), 256)).va;
        return r;
    }

    fn sync(self: *Runner) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    fn gemv(self: *Runner, x: u64, w: u64, out: u64, m: u32, n_rows: u32, k_cols: u32) !void {
        const args = abi.Hix2DenseGemvArgs{
            .x_va = x,
            .w_va = w,
            .out_f16_va = out,
            .out_f32_va = 0,
            .m_tokens = m,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .use_slc = 0,
        };
        try self.device.submitKernel(self.q, self.k.dense_gemv, .{ (n_rows + 1) / 2, m, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null);
    }

    const Proj = struct { w: u64, out: u64, n: u32 };

    /// out_i = x * w_i^T for every projection sharing the input `x` [m, k_cols]: one fused tiled GEMM launch
    /// for prefill, per-projection batched GEMV for decode-sized batches.
    fn proj(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        if (m < prefill_min_m) {
            for (ps) |p| try self.gemv(x, p.w, p.out, m, p.n, k_cols);
            return;
        }
        var segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg = undefined;
        for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w, .out_va = p.out, .g_begin = 0, .g_end = 0, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
        try dense_gemm.submit(self.device, self.q, self.k.gemm, m, k_cols, segs[0..ps.len], false);
    }

    /// out = (resid ? resid : 0) + rmsnorm(x) * w ; resid may equal out.
    fn rms(self: *Runner, x: u64, w: u64, resid: u64, out: u64, m: u32) !void {
        const args = abi.Hix2Lfm3RmsNormArgs{ .x_va = x, .w_va = w, .resid_va = resid, .out_va = out, .hidden = C.hidden, .eps = C.eps };
        try self.device.submitKernel(self.q, self.k.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null);
    }

    fn convLayer(self: *Runner, li: usize, h: u64, m: u32) !void {
        const l = &self.w.layers[li];
        try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * C.hidden }});
        const ca = abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = self.bcx,
            .w_va = l.conv_w,
            .state_va = self.conv_state[li],
            .out_va = self.t1,
            .hidden = C.hidden,
            .m_tokens = m,
            .ksize = C.conv_k,
            .update_state = 1,
        };
        try self.device.submitKernel(self.q, self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ca), null);
        try self.proj(self.t1, m, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
        try self.rms(self.ao, l.post_op_norm, h, h, m);
    }

    fn attnLayer(self: *Runner, li: usize, h: u64, m: u32, start_pos: u32) !void {
        const l = &self.w.layers[li];
        const sliding = C.kinds[li] == .sliding_attn;
        const qd: u32 = C.n_q * C.head_dim;
        const kd: u32 = C.n_kv * C.head_dim;
        try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{
            .{ .w = l.q_proj, .out = self.qb, .n = qd },
            .{ .w = l.k_proj, .out = self.kb, .n = kd },
            .{ .w = l.v_proj, .out = self.vb, .n = kd },
            .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
        });
        const pa = abi.Hix2Lfm3QkPrepArgs{
            .q_va = self.qb,
            .k_va = self.kb,
            .v_va = self.vb,
            .q_norm_w_va = l.q_norm,
            .k_norm_w_va = l.k_norm,
            .q_out_va = self.qo,
            .k_cache_va = self.k_cache[li],
            .v_cache_va = self.v_cache[li],
            .block_table_va = self.block_table,
            .page_size = page_size,
            .start_pos = start_pos,
            .n_q = C.n_q,
            .n_kv = C.n_kv,
            .head_dim = C.head_dim,
            .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
            .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
            .eps = C.eps,
        };
        try self.device.submitKernel(self.q, self.k.qk_prep, .{ m, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&pa), null);
        const aa = abi.Hix2Lfm3AttnArgs{
            .q_va = self.qo,
            .k_cache_va = self.k_cache[li],
            .v_cache_va = self.v_cache[li],
            .gate_va = self.gate,
            .out_va = self.ao,
            .block_table_va = self.block_table,
            .page_size = page_size,
            .start_pos = start_pos,
            .n_q = C.n_q,
            .n_kv = C.n_kv,
            .head_dim = C.head_dim,
            .window = if (sliding) C.sliding_window else 0,
            .m_tokens = m,
            .n_splits = 0,
            .partial_va = self.attn_partial,
        };
        try launchAttn(self.device, self.q, self.k, aa, null);
        try self.proj(self.ao, m, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
        try self.rms(self.t1, l.post_op_norm, h, h, m);
    }

    fn mlp(self: *Runner, li: usize, h: u64, m: u32) !void {
        const l = &self.w.layers[li];
        try self.rms(h, l.ffn_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{
            .{ .w = l.w1, .out = self.ma, .n = C.inter },
            .{ .w = l.w3, .out = self.mb, .n = C.inter },
        });
        const total: u64 = @as(u64, m) * C.inter;
        const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = total };
        try self.device.submitKernel(self.q, self.k.swiglu, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null);
        try self.proj(self.ms, m, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
        try self.rms(self.t1, l.post_ffn_norm, h, h, m);
    }

    /// Runs all layers on `h` ([m, hidden] f16, updated in place) for tokens at `start_pos..start_pos+m`.
    pub fn forward(self: *Runner, h: u64, m: u32, start_pos: u32, obs: ?Observer) !void {
        std.debug.assert(m <= self.max_m);
        for (0..C.layers) |li| {
            switch (C.kinds[li]) {
                .conv => try self.convLayer(li, h, m),
                .full_attn, .sliding_attn => try self.attnLayer(li, h, m, start_pos),
            }
            try self.mlp(li, h, m);
            if (obs) |o| {
                try self.sync();
                try o.on_layer(o.ctx, @intCast(li), h, m);
            }
        }
        try self.sync();
    }

    /// `out = embedding_norm(h)` for [m, hidden] rows (HF reports the last hidden state in this form).
    pub fn finalNorm(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.rms(h, self.w.embed_norm, 0, out, m);
        try self.sync();
    }

    /// Final norm + tied-embedding head for the LAST row of `h`; writes `vocab` f32 logits at `out_f32_va`.
    pub fn logitsLast(self: *Runner, h: u64, m: u32, out_f32_va: u64) !void {
        const last = h + @as(u64, m - 1) * C.hidden * 2;
        try self.rms(last, self.w.embed_norm, 0, self.n, 1);
        const args = abi.Hix2DenseGemvArgs{
            .x_va = self.n,
            .w_va = self.w.embed.va,
            .out_f16_va = 0,
            .out_f32_va = out_f32_va,
            .m_tokens = 1,
            .n_rows = C.vocab_size,
            .k_cols = C.hidden,
            .use_slc = 0,
        };
        try self.device.submitKernel(self.q, self.k.dense_gemv, .{ (C.vocab_size + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null);
        try self.sync();
    }
};
