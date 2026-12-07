//! LFM3-Omni-2B text backbone: weights upload + layer forward on the shared LFM block kernels.
//!
//! One layer = `h += post_norm(op(op_norm(h)))` then `h += post_norm(mlp(ffn_norm(h)))`, where `op` is
//! the gated short conv (13 layers) or gated GQA attention (6 full + 5 sliding-window layers).
//! Projections: batched GEMV for decode-sized batches, the shared tiled `dense_gemm` (fused per input) for prefill.
//! Attention: split-K kernel pair for decode-sized batches, the tiled GQA kernel for prefill (see `launchAttn`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const dense_gemm = @import("../dense_gemm.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;
const lfm3_pipe: hal.DispatchOpts = .{ .flush_doorbell = false };

pub const Kernels = struct {
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    post_add_rmsnorm: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    short_conv: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn_split: hal.KernelDesc,
    attn_combine: hal.KernelDesc,
    attn_tiled: hal.KernelDesc,
    dense_multi: hal.KernelDesc,
    gemv_f16_multi: hal.KernelDesc,
    argmax_rows: hal.KernelDesc,
    sample: hal.KernelDesc,
    gemm: dense_gemm.Kernels,
};

pub fn loadModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) !hal.ModuleHandle {
    var file_buf: [128]u8 = undefined;
    const filename = try std.fmt.bufPrint(&file_buf, "{s}.hsaco", .{name});
    return device.loadHsacoFile(allocator, io, 0, hsaco_dir, filename);
}

pub fn loadKernels(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Kernels {
    const blk = try loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
    const common = try loadModule(allocator, io, device, hsaco_dir, "common_ops");
    const gemm = try loadModule(allocator, io, device, hsaco_dir, "dense_gemm");
    return .{
        .embed_gather = try device.getKernel(blk, "hix2_lfm3_embed_gather_f16"),
        .rmsnorm = try device.getKernel(blk, "hix2_lfm3_rmsnorm_f16"),
        .post_add_rmsnorm = try device.getKernel(blk, "hix2_lfm3_post_add_rmsnorm_f16"),
        .swiglu = try device.getKernel(blk, "hix2_lfm3_swiglu_f16"),
        .short_conv = try device.getKernel(blk, "hix2_lfm3_short_conv_f16"),
        .qk_prep = try device.getKernel(blk, "hix2_lfm3_qk_prep_f16"),
        .attn_split = try device.getKernel(blk, "hix2_lfm3_attn_split_f16"),
        .attn_combine = try device.getKernel(blk, "hix2_lfm3_attn_combine_f16"),
        .attn_tiled = try device.getKernel(blk, "hix2_lfm3_attn_tiled_f16"),
        .dense_multi = try device.getKernel(common, "hix2_batched_dense_multi"),
        .gemv_f16_multi = try device.getKernel(common, "hix2_gemv_f16_multi"),
        .argmax_rows = try device.getKernel(common, "hix2_batched_softcap_argmax"),
        .sample = try device.getKernel(common, "hix2_sample_logits_f32"),
        .gemm = try dense_gemm.Kernels.load(device, gemm),
    };
}

/// Batches at or above this use tiled attention; GEMMs switch at `gemm_min_m`.
pub const prefill_min_m: u32 = 8;
pub const gemm_min_m: u32 = 17;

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
    const opts: hal.DispatchOpts = .{ .flush_doorbell = (sig != null) };
    return launchAttnImpl(device, q, k, args, sig, opts, null);
}

fn launchAttnImpl(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    args: abi.Hix2Lfm3AttnArgs,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
    graph_opt: ?*aql_graph.AqlGraph,
) !void {
    var a = args;
    const group = a.n_q / a.n_kv;
    if (a.m_tokens >= prefill_min_m and a.head_dim == 128 and group != 0 and 32 % group == 0) {
        const bq = 32 / group;
        try device.submitKernelEx(q, k.attn_tiled, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        return;
    }
    const ctx = a.start_pos + a.m_tokens;
    const span = if (a.window != 0) @min(ctx, a.window) else ctx;
    a.n_splits = std.math.clamp((span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
    if (a.n_splits == 1) {
        a.partial_va = 0;
        try device.submitKernelEx(q, k.attn_split, .{ 1, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
        return;
    }
    try device.submitKernelEx(q, k.attn_split, .{ a.n_splits, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), null, lfm3_pipe);
    if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
    try device.submitKernelEx(q, k.attn_combine, .{ a.m_tokens, a.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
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

pub fn upload(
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

/// Per-sequence state: conv ring buffers and paged K/V (identity block table) for one sequence of up to `max_ctx` tokens.
pub const SeqState = struct {
    /// All conv rings, contiguous (`conv_bytes`), so one copy snapshots/restores the whole recurrent state.
    conv_all: arena_mod.VramSlice,
    conv: [C.layers]arena_mod.VramSlice,
    k_cache: [C.layers]u64,
    v_cache: [C.layers]u64,
    block_table: u64,

    pub const conv_ring_bytes: usize = @as(usize, C.hidden) * (C.conv_k - 1) * 2;
    pub const conv_bytes: usize = blk: {
        var n: usize = 0;
        for (C.kinds) |kd| n += @intFromBool(kd == .conv);
        break :blk n * conv_ring_bytes;
    };
    comptime {
        std.debug.assert(conv_ring_bytes % 256 == 0);
    }

    /// K/V bytes of the first `tokens` positions of one attention layer (identity block table => contiguous).
    pub fn kvPrefixBytes(tokens: u32) usize {
        return @as(usize, tokens) * C.n_kv * C.head_dim * 2;
    }

    pub fn bytes(max_ctx: u32) usize {
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const kv = n_pages * page_size * @as(usize, C.n_kv) * C.head_dim * 2;
        var total: usize = n_pages * 4 + 256 + conv_bytes + 256;
        for (C.kinds) |kd| total += switch (kd) {
            .conv => 0,
            .full_attn, .sliding_attn => 2 * (kv + 256),
        };
        return total;
    }

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena, max_ctx: u32) !SeqState {
        var st: SeqState = undefined;
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const kv_bytes = n_pages * page_size * @as(usize, C.n_kv) * C.head_dim * 2;
        st.conv_all = try arena.alloc(conv_bytes, 256);
        var conv_off: usize = 0;
        for (0..C.layers) |i| {
            st.k_cache[i] = 0;
            st.v_cache[i] = 0;
            st.conv[i] = .{ .va = 0, .offset = 0, .size = 0 };
            switch (C.kinds[i]) {
                .conv => {
                    st.conv[i] = .{ .va = st.conv_all.va + conv_off, .offset = st.conv_all.offset + conv_off, .size = conv_ring_bytes };
                    conv_off += conv_ring_bytes;
                },
                .full_attn, .sliding_attn => {
                    st.k_cache[i] = (try arena.alloc(kv_bytes, 256)).va;
                    st.v_cache[i] = (try arena.alloc(kv_bytes, 256)).va;
                },
            }
        }
        const bt = try allocator.alloc(i32, n_pages);
        defer allocator.free(bt);
        for (bt, 0..) |*v, i| v.* = @intCast(i);
        st.block_table = (try arena.allocUpload(device, std.mem.sliceAsBytes(bt), 256)).va;
        try st.reset(allocator, device, arena);
        return st;
    }

    /// Start a new sequence: zero the conv rings (K/V need no clearing; they are written before being read).
    pub fn reset(self: *const SeqState, allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena) !void {
        try arena.zeroSlice(allocator, device, self.conv_all);
    }
};

/// A run of `rows` consecutive hidden-state rows belonging to one sequence, at positions start_pos...
pub const SeqRef = struct { st: *const SeqState, start_pos: u32, rows: u32 };

pub inline fn nowNs() u64 {
    return @intCast(util.common.nowNs());
}
pub var prof_enabled: bool = false;
var prof_init: bool = false;
var prof_submit: u64 = 0;
var prof_total: u64 = 0;
var prof_n: u64 = 0;
fn profStep(t0: u64, t2: u64) void {
    prof_total += t2 - t0;
    prof_n += 1;
    if (prof_n % 256 == 0) {
        std.debug.print("[lfm3-prof] decode forwardBatch: submit {d:.2} ms, total {d:.2} ms (avg of 256)\n", .{ @as(f64, @floatFromInt(prof_submit)) / 256e6, @as(f64, @floatFromInt(prof_total)) / 256e6 });
        prof_submit = 0;
        prof_total = 0;
    }
}

const Lfm3GraphKey = struct {
    block_table: u64,
    conv_all_va: u64,
    h_va: u64,
    full_splits: u32,
    sliding_splits: u32,
};
const Lfm3GraphCache = aql_graph.AqlGraphCache(Lfm3GraphKey, 8, 512 * 1024);

pub const Runner = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Kernels,
    w: Weights,
    max_m: u32,
    max_batch: u32,
    attn_partial: u64,
    /// Per-sequence descriptors of the current decode batch (batched conv / QK / attention launches).
    desc_va: u64,
    batched: bool,
    bat_conv: bool,
    bat_attn: bool,
    env_no_batched: bool,
    env_batch_parts: u8,
    env_desc_debug: bool,
    env_no_graphs: bool,
    env_prof: bool,
    graph_cache: Lfm3GraphCache = .{},
    active_graph: ?*aql_graph.AqlGraph = null,
    batch_n: u32,
    batch_max_ctx: u32,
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
    ids: u64,
    buf: hal.GpuBuf,
    logits: u64,
    out_tok: u64,
    /// Arena bytes `init` consumes for chunks of up to `max_m` tokens.
    pub fn bytes(max_m: u32, max_batch: u32) usize {
        const per_tok: usize = 2 * (C.hidden * 6 + 3 * C.hidden + 2 * C.n_kv * C.head_dim + C.n_q + 3 * C.inter) + 4;
        return per_tok * max_m + attnPartialBytes(@max(prefill_min_m, max_batch), C.n_q, C.head_dim) + @as(usize, max_batch) * @sizeOf(abi.Hix2Lfm3SeqDesc) + @as(usize, max_batch) * C.vocab_size * 4 + 20 * 256;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: Kernels,
        w: Weights,
        arena: *arena_mod.VramArena,
        max_m: u32,
        max_batch: u32,
    ) !Runner {
        const H: usize = C.hidden;
        const M: usize = max_m;
        var r: Runner = undefined;
        r.allocator = allocator;
        r.device = device;
        r.q = q;
        r.sig = sig;
        r.k = k;
        r.w = w;
        r.max_m = max_m;
        r.attn_partial = (try arena.alloc(attnPartialBytes(@max(prefill_min_m, max_batch), C.n_q, C.head_dim), 256)).va;
        r.desc_va = (try arena.alloc(@as(usize, max_batch) * @sizeOf(abi.Hix2Lfm3SeqDesc), 256)).va;
        r.batched = false;
        r.bat_conv = false;
        r.bat_attn = false;
        r.env_no_batched = std.c.getenv("HIX2_LFM3_NO_BATCHED") != null;
        r.env_batch_parts = if (std.c.getenv("HIX2_LFM3_BATCH_PARTS")) |v| (std.fmt.parseInt(u8, std.mem.span(v), 10) catch 3) else 3;
        r.env_desc_debug = std.c.getenv("HIX2_LFM3_DESC_DEBUG") != null;
        r.env_no_graphs = std.c.getenv("HIX2_LFM3_NO_GRAPHS") != null;
        r.graph_cache = .{};
        r.active_graph = null;
        r.batch_n = 0;
        r.batch_max_ctx = 0;
        if (!prof_init) {
            prof_init = true;
            prof_enabled = std.c.getenv("HIX2_LFM3_PROF") != null;
        }
        r.env_prof = prof_enabled;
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
        r.ids = (try arena.alloc(M * 4, 256)).va;
        r.buf = arena.buf;
        r.max_batch = max_batch;
        r.logits = (try arena.alloc(@as(usize, max_batch) * C.vocab_size * 4, 256)).va;
        r.out_tok = (try arena.alloc(@as(usize, max_batch) * 4 + 256, 256)).va;
        return r;
    }

    pub fn deinit(self: *Runner) void {
        self.graph_cache.deinit();
    }

    pub fn sync(self: *Runner) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    fn submit(self: *Runner, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, k, grid, block, 0, std.mem.asBytes(args), null, lfm3_pipe);
    }

    const Proj = struct { w: u64, out: u64, n: u32 };

    /// out_i = x * w_i^T for every projection sharing the input `x` [m, k_cols] (f16 out): one fused tiled GEMM
    /// launch for prefill-sized batches, one fused multi-segment batched GEMV below `gemm_min_m`.
    fn proj(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        if (m < gemm_min_m) {
            var segs: [abi.HIX2_BATCHED_DENSE_MAX_SEGS]abi.Hix2BatchedDenseSeg = undefined;
            for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w, .w_scale_va = 0, .out_va = p.out, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
            return self.multi(m, k_cols, segs[0..ps.len]);
        }
        var segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg = undefined;
        for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w, .out_va = p.out, .g_begin = 0, .g_end = 0, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
        try dense_gemm.submitEx(self.device, self.q, self.k.gemm, m, k_cols, segs[0..ps.len], false, lfm3_pipe);
    }

    fn multi(self: *Runner, m: u32, k_cols: u32, segs: []const abi.Hix2BatchedDenseSeg) !void {
        var args: abi.Hix2BatchedDenseMultiArgs = std.mem.zeroes(abi.Hix2BatchedDenseMultiArgs);
        args.num_segs = @intCast(segs.len);
        args.m_batch = m;
        args.k_cols = k_cols;
        args.use_slc = 1;
        var tiles: u32 = 0;
        var fp16_only = true;
        for (segs, 0..) |sg, i| {
            args.segs[i] = sg;
            tiles += (sg.n_rows + 3) / 4;
            if (sg.w_scale_va != 0) fp16_only = false;
        }
        if (m == 1 and fp16_only) {
            try self.submit(self.k.gemv_f16_multi, .{ tiles, 1, 1 }, .{ 128, 1, 1 }, &args);
            return;
        }
        const batch_tiles = (m + abi.HIX2_MAX_BATCH_DECODE - 1) / abi.HIX2_MAX_BATCH_DECODE;
        try self.submit(self.k.dense_multi, .{ tiles, batch_tiles, 1 }, .{ 128, 1, 1 }, &args);
    }

    /// out = (resid ? resid : 0) + rmsnorm(x) * w ; resid may equal out.
    fn rms(self: *Runner, x: u64, w: u64, resid: u64, out: u64, m: u32) !void {
        const args = abi.Hix2Lfm3RmsNormArgs{ .x_va = x, .w_va = w, .resid_va = resid, .out_va = out, .hidden = C.hidden, .eps = C.eps };
        try self.submit(self.k.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    /// resid += rmsnorm(x) * w_post; out_next = rmsnorm(resid) * w_next.
    fn postAddRms(self: *Runner, x: u64, w_post: u64, resid: u64, w_next: u64, out_next: u64, m: u32) !void {
        const args = abi.Hix2Lfm3PostAddRmsNormArgs{
            .x_va = x,
            .w_post_va = w_post,
            .resid_va = resid,
            .w_next_va = w_next,
            .out_next_va = out_next,
            .hidden = C.hidden,
            .eps = C.eps,
        };
        try self.submit(self.k.post_add_rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn convLayer(self: *Runner, refs: []const SeqRef, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        if (!normed_in) try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * C.hidden }});
        if (self.bat_conv) {
            const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = 0, .out_va = self.t1, .hidden = C.hidden, .m_tokens = 1, .ksize = C.conv_k, .update_state = 1, .desc_va = self.desc_va, .layer = @intCast(li), .pad = 0 };
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, self.batch_n, 1 }, .{ 128, 1, 1 }, &ca);
        }
        var row: u64 = 0;
        for (if (self.bat_conv) refs[0..0] else refs) |r| {
            const ca = abi.Hix2Lfm3ShortConvArgs{
                .bcx_va = self.bcx + row * 3 * C.hidden * 2,
                .w_va = l.conv_w,
                .state_va = r.st.conv[li].va,
                .out_va = self.t1 + row * C.hidden * 2,
                .hidden = C.hidden,
                .m_tokens = r.rows,
                .ksize = C.conv_k,
                .update_state = 1,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, &ca);
            row += r.rows;
        }
        try self.proj(self.t1, m, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
        if (next_norm != 0) {
            try self.postAddRms(self.ao, l.post_op_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.ao, l.post_op_norm, h, h, m);
        }
    }

    fn attnLayer(self: *Runner, refs: []const SeqRef, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        const sliding = C.kinds[li] == .sliding_attn;
        const qd: u32 = C.n_q * C.head_dim;
        const kd: u32 = C.n_kv * C.head_dim;
        if (!normed_in) try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{
            .{ .w = l.q_proj, .out = self.qb, .n = qd },
            .{ .w = l.k_proj, .out = self.kb, .n = kd },
            .{ .w = l.v_proj, .out = self.vb, .n = kd },
            .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
        });
        if (self.bat_attn) {
            const n = self.batch_n;
            const pa = abi.Hix2Lfm3QkPrepArgs{
                .q_va = self.qb,
                .k_va = self.kb,
                .v_va = self.vb,
                .q_norm_w_va = l.q_norm,
                .k_norm_w_va = l.k_norm,
                .q_out_va = self.qo,
                .k_cache_va = 0,
                .v_cache_va = 0,
                .block_table_va = 0,
                .page_size = page_size,
                .start_pos = 0,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                .eps = C.eps,
                .desc_va = self.desc_va,
                .layer = @intCast(li),
                .pad = 0,
            };
            try self.submit(self.k.qk_prep, .{ n, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, &pa);
            const span = if (sliding) @min(self.batch_max_ctx, C.sliding_window) else self.batch_max_ctx;
            const n_splits = std.math.clamp((span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
            const aa = abi.Hix2Lfm3AttnArgs{
                .q_va = self.qo,
                .k_cache_va = 0,
                .v_cache_va = 0,
                .gate_va = self.gate,
                .out_va = self.ao,
                .block_table_va = 0,
                .page_size = page_size,
                .start_pos = 0,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .window = if (sliding) C.sliding_window else 0,
                .m_tokens = n,
                .n_splits = n_splits,
                .partial_va = if (n_splits == 1) 0 else self.attn_partial,
                .desc_va = self.desc_va,
                .layer = @intCast(li),
                .pad = 0,
            };
            const group = C.n_q / C.n_kv;
            try self.submit(self.k.attn_split, .{ aa.n_splits, C.n_kv, n }, .{ 32 * group, 1, 1 }, &aa);
            if (n_splits > 1) {
                try self.submit(self.k.attn_combine, .{ n, C.n_q, 1 }, .{ 32, 1, 1 }, &aa);
            }
        }
        var row: u64 = 0;
        for (if (self.bat_attn) refs[0..0] else refs) |r| {
            const pa = abi.Hix2Lfm3QkPrepArgs{
                .q_va = self.qb + row * qd * 2,
                .k_va = self.kb + row * kd * 2,
                .v_va = self.vb + row * kd * 2,
                .q_norm_w_va = l.q_norm,
                .k_norm_w_va = l.k_norm,
                .q_out_va = self.qo + row * qd * 2,
                .k_cache_va = r.st.k_cache[li],
                .v_cache_va = r.st.v_cache[li],
                .block_table_va = r.st.block_table,
                .page_size = page_size,
                .start_pos = r.start_pos,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                .eps = C.eps,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try self.submit(self.k.qk_prep, .{ r.rows, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, &pa);
            if (self.active_graph) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3QkPrepArgs, "start_pos"), .pos_u32);
            const aa = abi.Hix2Lfm3AttnArgs{
                .q_va = self.qo + row * qd * 2,
                .k_cache_va = r.st.k_cache[li],
                .v_cache_va = r.st.v_cache[li],
                .gate_va = self.gate + row * C.n_q * 2,
                .out_va = self.ao + row * qd * 2,
                .block_table_va = r.st.block_table,
                .page_size = page_size,
                .start_pos = r.start_pos,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .window = if (sliding) C.sliding_window else 0,
                .m_tokens = r.rows,
                .n_splits = 0,
                .partial_va = self.attn_partial,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try launchAttnImpl(self.device, self.q, self.k, aa, null, lfm3_pipe, self.active_graph);
            row += r.rows;
        }
        try self.proj(self.ao, m, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
        if (next_norm != 0) {
            try self.postAddRms(self.t1, l.post_op_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.t1, l.post_op_norm, h, h, m);
        }
    }

    fn mlp(self: *Runner, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        if (!normed_in) try self.rms(h, l.ffn_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{
            .{ .w = l.w1, .out = self.ma, .n = C.inter },
            .{ .w = l.w3, .out = self.mb, .n = C.inter },
        });
        const total: u64 = @as(u64, m) * C.inter;
        const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = total };
        try self.submit(self.k.swiglu, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, &sa);
        try self.proj(self.ms, m, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
        if (next_norm != 0) {
            try self.postAddRms(self.t1, l.post_ffn_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.t1, l.post_ffn_norm, h, h, m);
        }
    }

    /// Queues all layers over the rows of `h` without trailing sync (unless `obs != null`).
    /// Call `sync()` or `sampleRows()` afterward before reading results on host.
    pub fn forwardBatchAsync(self: *Runner, refs: []const SeqRef, h: u64, obs: ?Observer) !void {
        const t0 = nowNs();
        var m: u32 = 0;
        var all_decode = refs.len >= 2 and refs.len <= @min(self.max_batch, 16);
        for (refs) |r| {
            m += r.rows;
            if (r.rows != 1) all_decode = false;
        }
        std.debug.assert(m <= self.max_m);
        self.batched = all_decode and !self.env_no_batched;
        self.bat_conv = self.batched and self.env_batch_parts & 1 != 0;
        self.bat_attn = self.batched and self.env_batch_parts & 2 != 0;

        const use_graph = (obs == null) and !self.env_no_graphs and (refs.len == 1 and refs[0].rows == 1);
        var graph_entry: ?*Lfm3GraphCache.Entry = null;
        var capturing = false;
        if (use_graph) {
            const r0 = refs[0];
            const ctx = r0.start_pos + 1;
            const full_splits = std.math.clamp((ctx + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
            const sl_span = @min(ctx, C.sliding_window);
            const sliding_splits = std.math.clamp((sl_span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
            const gkey = Lfm3GraphKey{
                .block_table = r0.st.block_table,
                .conv_all_va = r0.st.conv_all.va,
                .h_va = h,
                .full_splits = full_splits,
                .sliding_splits = sliding_splits,
            };
            var hit = false;
            const ent = try self.graph_cache.acquire(self.allocator, self.device, self.q.dev_idx, gkey, &hit);
            graph_entry = ent;
            if (hit) {
                const pos_arr = [_]u32{r0.start_pos};
                ent.graph.applyPatches(&pos_arr, &.{0.0});
                try self.device.replayGraph(self.q, &ent.graph, null);
                if (self.env_prof) prof_submit += nowNs() - t0;
                return;
            }
            try self.device.beginGraphCapture(self.q, &ent.graph);
            capturing = true;
            self.active_graph = &ent.graph;
        }
        errdefer if (capturing) {
            self.active_graph = null;
            self.device.endGraphCapture(self.q) catch {};
            if (graph_entry) |ent| self.graph_cache.invalidate(ent);
        };

        if (self.batched) {
            var descs: [16]abi.Hix2Lfm3SeqDesc = undefined;
            var max_ctx: u32 = 0;
            for (refs, 0..) |r, i| {
                var d: abi.Hix2Lfm3SeqDesc = std.mem.zeroes(abi.Hix2Lfm3SeqDesc);
                for (0..C.layers) |li| {
                    d.conv_state[li] = if (C.kinds[li] == .conv) r.st.conv[li].va else 0;
                    d.k_cache[li] = r.st.k_cache[li];
                    d.v_cache[li] = r.st.v_cache[li];
                }
                d.block_table = r.st.block_table;
                d.start_pos = r.start_pos;
                descs[i] = d;
                max_ctx = @max(max_ctx, r.start_pos + 1);
            }
            self.batch_n = @intCast(refs.len);
            self.batch_max_ctx = max_ctx;
            try self.device.copyH2D(self.buf, @intCast(self.desc_va - self.buf.va), std.mem.sliceAsBytes(descs[0..refs.len]));
            if (self.env_desc_debug) {
                var back: [16]abi.Hix2Lfm3SeqDesc = undefined;
                try self.device.copyD2H(std.mem.sliceAsBytes(back[0..refs.len]), self.buf, @intCast(self.desc_va - self.buf.va));
                for (back[0..refs.len], 0..) |d, i| std.debug.print("[desc] seq {d}: conv0=0x{x} k2=0x{x} bt=0x{x} pos={d} (host conv0=0x{x}) sizeof={d} desc_va=0x{x}\n", .{ i, d.conv_state[0], d.k_cache[2], d.block_table, d.start_pos, descs[i].conv_state[0], @sizeOf(abi.Hix2Lfm3SeqDesc), self.desc_va });
            }
        }
        const fuse_norms = (obs == null);
        if (fuse_norms) {
            try self.rms(h, self.w.layers[0].op_norm, 0, self.n, m);
        }
        for (0..C.layers) |li| {
            const ffn_w = if (fuse_norms) self.w.layers[li].ffn_norm else 0;
            const next_op_w = if (fuse_norms and li + 1 < C.layers) self.w.layers[li + 1].op_norm else 0;
            switch (C.kinds[li]) {
                .conv => try self.convLayer(refs, li, h, m, fuse_norms, ffn_w),
                .full_attn, .sliding_attn => try self.attnLayer(refs, li, h, m, fuse_norms, ffn_w),
            }
            try self.mlp(li, h, m, fuse_norms, next_op_w);
            if (obs) |o| {
                try self.sync();
                try o.on_layer(o.ctx, @intCast(li), h, m);
            }
        }
        if (capturing) {
            self.active_graph = null;
            try self.device.endGraphCapture(self.q);
            capturing = false;
            try self.device.replayGraph(self.q, &graph_entry.?.graph, null);
        }
        if (self.env_prof and obs == null and refs.len > 0 and refs[0].rows == 1) prof_submit += nowNs() - t0;
    }

    /// Runs all layers over the rows of `h` ([sum(rows), hidden] f16, updated in place). Row blocks follow `refs`
    /// in order: a prefill chunk of one sequence, or one decode row per sequence.
    pub fn forwardBatch(self: *Runner, refs: []const SeqRef, h: u64, obs: ?Observer) !void {
        const t0 = nowNs();
        try self.forwardBatchAsync(refs, h, obs);
        if (obs == null) try self.sync();
        if (self.env_prof and obs == null and refs.len > 0 and refs[0].rows == 1) profStep(t0, nowNs());
    }

    pub fn recordDecodeProf(self: *Runner, t0_ns: u64) void {
        if (self.env_prof) profStep(t0_ns, nowNs());
    }

    pub fn layerWeightBytes() usize {
        var total: usize = 0;
        const h: usize = C.hidden;
        const it: usize = C.inter;
        const qd: usize = @as(usize, C.n_q) * C.head_dim;
        const kd: usize = @as(usize, C.n_kv) * C.head_dim;
        for (C.kinds) |kd_kind| {
            total += (3 * it * h + 4 * h) * 2;
            total += switch (kd_kind) {
                .conv => (3 * h * h + h * C.conv_k + h * h) * 2,
                .full_attn, .sliding_attn => (qd * h + 2 * kd * h + h * qd + @as(usize, C.n_q) * h + 2 * C.head_dim) * 2,
            };
        }
        return total;
    }

    /// Synced per-op breakdown of 1 decode step at `pos` + `lm_head` (`HIX2_LFM3_PROF=2`).
    pub fn profileDecode(self: *Runner, st: *const SeqState, h: u64, pos: u32, out: *std.Io.Writer) !void {
        const ref = [_]SeqRef{.{ .st = st, .start_pos = pos, .rows = 1 }};
        const dt = struct {
            fn f(r: *Runner, t0: u64) !f64 {
                try r.sync();
                return @as(f64, @floatFromInt(nowNs() - t0)) / 1.0e6;
            }
        }.f;
        var rms_ms: f64 = 0;
        var op_gemv_ms: f64 = 0;
        var mlp_gemv_ms: f64 = 0;
        var conv_ms: f64 = 0;
        var qk_ms: f64 = 0;
        var attn_ms: f64 = 0;
        var swiglu_ms: f64 = 0;
        for (0..C.layers) |li| {
            const l = &self.w.layers[li];
            var t0 = nowNs();
            try self.rms(h, l.op_norm, 0, self.n, 1);
            rms_ms += try dt(self, t0);
            switch (C.kinds[li]) {
                .conv => {
                    t0 = nowNs();
                    try self.proj(self.n, 1, C.hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                    t0 = nowNs();
                    const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = st.conv[li].va, .out_va = self.t1, .hidden = C.hidden, .m_tokens = 1, .ksize = C.conv_k, .update_state = 0, .desc_va = 0, .layer = 0, .pad = 0 };
                    try self.device.submitKernel(self.q, self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ca), null);
                    conv_ms += try dt(self, t0);
                    t0 = nowNs();
                    try self.proj(self.t1, 1, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                },
                .full_attn, .sliding_attn => {
                    const sliding = C.kinds[li] == .sliding_attn;
                    const qd: u32 = C.n_q * C.head_dim;
                    const kd: u32 = C.n_kv * C.head_dim;
                    t0 = nowNs();
                    try self.proj(self.n, 1, C.hidden, &.{
                        .{ .w = l.q_proj, .out = self.qb, .n = qd },
                        .{ .w = l.k_proj, .out = self.kb, .n = kd },
                        .{ .w = l.v_proj, .out = self.vb, .n = kd },
                        .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
                    });
                    op_gemv_ms += try dt(self, t0);
                    t0 = nowNs();
                    const pa = abi.Hix2Lfm3QkPrepArgs{
                        .q_va = self.qb,
                        .k_va = self.kb,
                        .v_va = self.vb,
                        .q_norm_w_va = l.q_norm,
                        .k_norm_w_va = l.k_norm,
                        .q_out_va = self.qo,
                        .k_cache_va = st.k_cache[li],
                        .v_cache_va = st.v_cache[li],
                        .block_table_va = st.block_table,
                        .page_size = page_size,
                        .start_pos = pos,
                        .n_q = C.n_q,
                        .n_kv = C.n_kv,
                        .head_dim = C.head_dim,
                        .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                        .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                        .eps = C.eps,
                        .desc_va = 0,
                        .layer = 0,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.qk_prep, .{ 1, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&pa), null);
                    qk_ms += try dt(self, t0);
                    t0 = nowNs();
                    const aa = abi.Hix2Lfm3AttnArgs{
                        .q_va = self.qo,
                        .k_cache_va = st.k_cache[li],
                        .v_cache_va = st.v_cache[li],
                        .gate_va = self.gate,
                        .out_va = self.ao,
                        .block_table_va = st.block_table,
                        .page_size = page_size,
                        .start_pos = pos,
                        .n_q = C.n_q,
                        .n_kv = C.n_kv,
                        .head_dim = C.head_dim,
                        .window = if (sliding) C.sliding_window else 0,
                        .m_tokens = 1,
                        .n_splits = 0,
                        .partial_va = self.attn_partial,
                        .desc_va = 0,
                        .layer = 0,
                        .pad = 0,
                    };
                    try launchAttn(self.device, self.q, self.k, aa, null);
                    attn_ms += try dt(self, t0);
                    t0 = nowNs();
                    try self.proj(self.ao, 1, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                },
            }
            const op_out = if (C.kinds[li] == .conv) self.ao else self.t1;
            t0 = nowNs();
            try self.rms(op_out, l.post_op_norm, h, h, 1);
            rms_ms += try dt(self, t0);
            t0 = nowNs();
            try self.rms(h, l.ffn_norm, 0, self.n, 1);
            rms_ms += try dt(self, t0);
            t0 = nowNs();
            try self.proj(self.n, 1, C.hidden, &.{ .{ .w = l.w1, .out = self.ma, .n = C.inter }, .{ .w = l.w3, .out = self.mb, .n = C.inter } });
            mlp_gemv_ms += try dt(self, t0);
            t0 = nowNs();
            const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = C.inter };
            try self.device.submitKernel(self.q, self.k.swiglu, .{ (C.inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null);
            swiglu_ms += try dt(self, t0);
            t0 = nowNs();
            try self.proj(self.ms, 1, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
            mlp_gemv_ms += try dt(self, t0);
            t0 = nowNs();
            try self.rms(self.t1, l.post_ffn_norm, h, h, 1);
            rms_ms += try dt(self, t0);
        }
        const t_lm0 = nowNs();
        var sp_tok: [1]u32 = undefined;
        try self.sampleRows(h, &.{.{}}, &.{0.0}, &sp_tok);
        const lm_ms = @as(f64, @floatFromInt(nowNs() - t_lm0)) / 1.0e6;
        _ = ref;
        try out.print("  [prof ctx {d}] rms={d:.2}ms op_gemv={d:.2}ms conv={d:.2}ms qk={d:.2}ms attn={d:.2}ms mlp_gemv={d:.2}ms swiglu={d:.2}ms lm+argmax={d:.2}ms\n", .{ pos, rms_ms, op_gemv_ms, conv_ms, qk_ms, attn_ms, mlp_gemv_ms, swiglu_ms, lm_ms });
    }

    /// One sequence: tokens at `start_pos..start_pos+m`.
    pub fn forward(self: *Runner, st: *const SeqState, h: u64, m: u32, start_pos: u32, obs: ?Observer) !void {
        try self.forwardBatch(&.{.{ .st = st, .start_pos = start_pos, .rows = m }}, h, obs);
    }

    /// h[t,:] = embed[ids[t],:] for host token ids (device gather; `h` is [ids.len, hidden] f16).
    pub fn embed(self: *Runner, arena: *arena_mod.VramArena, ids: []const u32, h: u64) !void {
        std.debug.assert(ids.len <= self.max_m);
        try self.device.copyH2D(arena.buf, @intCast(self.ids - arena.buf.va), std.mem.sliceAsBytes(ids));
        const a = abi.Hix2Lfm3EmbedArgs{ .embed_va = self.w.embed.va, .ids_va = self.ids, .out_va = h, .hidden = C.hidden, .m_tokens = @intCast(ids.len) };
        try self.submit(self.k.embed_gather, .{ @intCast(ids.len), 1, 1 }, .{ 256, 1, 1 }, &a);
    }

    /// Queued `out = embedding_norm(h)` without trailing sync.
    pub fn finalNormAsync(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.rms(h, self.w.embed_norm, 0, out, m);
    }

    /// `out = embedding_norm(h)` for [m, hidden] rows (HF reports the last hidden state in this form).
    pub fn finalNorm(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.finalNormAsync(h, out, m);
        try self.sync();
    }

    /// Final norm + tied head for `n` rows starting at `rows_va`: f32 logits [n, vocab] into `out_f32_va` (queued).
    fn rowsLogits(self: *Runner, rows_va: u64, n: u32, out_f32_va: u64) !void {
        try self.rms(rows_va, self.w.embed_norm, 0, self.n, n);
        const seg = [_]abi.Hix2BatchedDenseSeg{.{ .x_va = self.n, .w_va = self.w.embed.va, .w_scale_va = 0, .out_va = out_f32_va, .n_rows = C.vocab_size, .ldx = C.hidden, .ldo = C.vocab_size, .out_f32 = 1 }};
        try self.multi(n, C.hidden, &seg);
    }

    /// Logits of the last row, synced (golden test).
    pub fn logitsLast(self: *Runner, h: u64, m: u32, out_f32_va: u64) !void {
        try self.rowsLogits(h + @as(u64, m - 1) * C.hidden * 2, 1, out_f32_va);
        try self.sync();
    }

    /// Next token for each of `n` rows at `rows_va` (n <= max_batch), sampled on the device: greedy rows by one
    /// batched argmax, temperature rows by the sampling kernel (`rand_u01[i]` is the per-step draw). Only 4 bytes
    /// per row cross PCIe.
    pub fn sampleRows(self: *Runner, rows_va: u64, sps: []const util.sampling.SamplingParams, rand_u01: []const f32, out: []u32) !void {
        const n: u32 = @intCast(sps.len);
        std.debug.assert(n <= self.max_batch and out.len == n and rand_u01.len == n);
        try self.rowsLogits(rows_va, n, self.logits);
        const ba = abi.Hix2BatchedSoftcapArgmaxArgs{ .logits_va = self.logits, .out_tok_va = self.out_tok, .m_batch = n, .vocab_size = C.vocab_size, .softcap = 0.0, .pad = 0 };
        try self.submit(self.k.argmax_rows, .{ n, 1, 1 }, .{ 256, 1, 1 }, &ba);
        for (sps, 0..) |sp, i| {
            if (sp.temperature <= 0.0) continue;
            const a = abi.Hix2SampleLogitsArgs{
                .logits_va = self.logits + @as(u64, i) * C.vocab_size * 4,
                .out_tok_va = self.out_tok + @as(u64, i) * 4,
                .vocab_size = C.vocab_size,
                .top_k = sp.top_k,
                .softcap = 0.0,
                .temperature = sp.temperature,
                .top_p = sp.top_p,
                .rand_u01 = rand_u01[i],
            };
            try self.submit(self.k.sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &a);
        }
        try self.sync();
        try self.device.copyD2H(std.mem.sliceAsBytes(out), self.buf, @intCast(self.out_tok - self.buf.va));
    }
};
