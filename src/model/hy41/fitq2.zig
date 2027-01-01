//! Hy4.1-Flash FITQ 2.0 loader, VRAM budget estimator, and GPU dispatch helpers.
//!
//! Supports `wrldsuksgo2mars/Hy4.1-flash-FITQ2-4bpw-cal-v5` and any FITQ 2.0
//! `hy_v4_flash` checkpoint across TP=1/2/4/8 + striped EP=TP:
//!   - All TP=4 shard boundaries (`8192/4`, `16384/4`, `14336/4`, `28672/4`,
//!     `13824/4`, `1536/4`, `120832/4`) are divisible by 128 (`had_block_in`).
//!   - Routed MoE experts (`model.layers.{l}.mlp.experts.{e}.{gate_up,down}`,
//!     no `.weight` suffix) are loaded striped under EP (`global = local * ep_world + ep_rank`)
//!     matching `kir_resolve_local_eid`.
//!   - Engram tables (4x exact BF16) remain strictly on NVMe disk (0 GiB VRAM).
//!   - `embed_tokens` (`int8row`), `kv_b_proj` (`plain8`/`packed`), and Engram
//!     `key_projs`/`value_proj` (`plain8`/`packed`) are decoded to BF16 on load
//!     so existing MLA/Engram/embed kernels run unchanged.
//!   - DFly2.1 BF16 drafter (91 exact BF16 tensors, target FITQ2 lm_head) loads when `load_dfly == true`.

const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const fitq_mod = @import("../../loader/fitq.zig");
const fitq2_mod = @import("../../loader/fitq2.zig");
const fitq = @import("../../loader/fitq_loader_common.zig");
const fitq2_proj = @import("../deepseek41/fitq2_projection.zig");
const fitq2_twopass = @import("../fitq2_twopass.zig");
const hy_cfg = @import("config.zig");
const hy_weights = @import("weights.zig");

pub const Projection = fitq2_proj.Projection;
pub const ProjScratch = fitq2_proj.Scratch;

pub fn isFitq2Dir(io: std.Io, model_dir: []const u8) bool {
    return fitq.isFitq2Path(io, model_dir);
}

/// Packs `(n_experts, ep_world, ep_rank)` to match `kir_resolve_local_eid`:
///   bits [15:0]  = n_experts
///   bits [23:16] = ep_world
///   bits [31:24] = ep_rank
pub fn packEpMod(n_experts: u32, ep_world: u32, ep_rank: u32) u32 {
    return (ep_rank << 24) | (ep_world << 16) | (n_experts & 0xFFFF);
}

pub const Hy41Fitq2Layer = struct {
    is_dense: bool = false,
    // TP-sharded attention projections
    q_b_proj: Projection = undefined,
    linear_gate: Projection = undefined,
    o_proj: Projection = undefined,
    // L0 dense MLP (when is_dense == true)
    dense_gate: Projection = undefined,
    dense_up: Projection = undefined,
    dense_down: Projection = undefined,
    // L1..41 LatentMoE + shared (when is_dense == false)
    routed_down_proj: Projection = undefined,
    routed_up_proj: Projection = undefined,
    shared_gate: Projection = undefined,
    shared_up: Projection = undefined,
    shared_down: Projection = undefined,
    // Striped EP routed experts
    gate_up_descs_va: u64 = 0,
    down_descs_va: u64 = 0,
    gate_up_codes: u32 = 0,
    down_codes: u32 = 0,
    gate_up_sign_in_va: u64 = 0,
    gate_up_rot_in: u32 = 1,
};

pub const Hy41Fitq2Weights = struct {
    allocator: std.mem.Allocator,
    lm_head: Projection,
    layers: []Hy41Fitq2Layer,
    packed_ep_mod: u32,

    pub fn deinit(self: *Hy41Fitq2Weights) void {
        self.allocator.free(self.layers);
    }
};

pub const Plain8FastKernels = struct {
    xor80_u8_to_i8: ?hal.KernelDesc = null,
    plain8_m8: ?hal.KernelDesc = null,
    quant_a8_blk128_fast: ?hal.KernelDesc = null,
    unrot_out_fast: ?hal.KernelDesc = null,
    moe_unrot_reduce_fast: ?hal.KernelDesc = null,
    clamped_swiglu_quant_fast: ?hal.KernelDesc = null,
    verify_bytes_m8: ?hal.KernelDesc = null,
};

pub const MoeSortKernels = struct {
    sort_hist: hal.KernelDesc,
    sort_scatter: hal.KernelDesc,
    group_small_m: hal.KernelDesc,
};

pub const MOE_SORT_MAX_CTAS: usize = 32;
pub const MOE_SORT_MAX_LOCAL_EXP: usize = 512;

pub const MoeScratch = struct {
    in_q: ProjScratch,
    gate_up: arena_mod.VramSlice,
    mid_q: ProjScratch,
    down_pairs: arena_mod.VramSlice,
    sorted_ids: arena_mod.VramSlice,
    cta_info: arena_mod.VramSlice,
    num_ctas: arena_mod.VramSlice,
    cta_hist: arena_mod.VramSlice,
    groups: arena_mod.VramSlice,
    num_uniq: arena_mod.VramSlice,

    pub fn estimateBytes(max_batch: u32, top_k: u32, rdim: u32, mid: u32) usize {
        const mb: usize = max_batch;
        const pairs: usize = mb * top_k;
        const in_blk = mb * ((@as(usize, rdim) + 127) / 128);
        const mid_blk = pairs * ((@as(usize, mid) + 127) / 128);
        const max_tiles: usize = (pairs + 15 * MOE_SORT_MAX_LOCAL_EXP) / 16 + 16;
        return align256(mb * rdim) + align256(in_blk * 4) + align256(in_blk * 4) +
            align256(pairs * 2 * mid * 2) +
            align256(pairs * mid) + align256(mid_blk * 4) + align256(mid_blk * 4) +
            align256(pairs * rdim * 2) +
            align256(pairs * 4) +
            align256(max_tiles * @sizeOf(abi.Hix2MoeCtaInfo)) +
            256 +
            align256(MOE_SORT_MAX_CTAS * MOE_SORT_MAX_LOCAL_EXP * 4) +
            align256(128 * @sizeOf(abi.Hix2MoeUniqueGroup)) +
            256 +
            4096;
    }

    pub fn alloc(arena: *arena_mod.VramArena, max_batch: u32, top_k: u32, rdim: u32, mid: u32) !MoeScratch {
        const pairs: u32 = max_batch * top_k;
        const max_tiles: usize = (@as(usize, pairs) + 15 * MOE_SORT_MAX_LOCAL_EXP) / 16 + 16;
        return .{
            .in_q = try ProjScratch.alloc(arena, max_batch, rdim),
            .gate_up = try arena.alloc(@as(usize, pairs) * 2 * mid * 2, 256),
            .mid_q = try ProjScratch.alloc(arena, pairs, mid),
            .down_pairs = try arena.alloc(@as(usize, pairs) * rdim * 2, 256),
            .sorted_ids = try arena.alloc(@as(usize, pairs) * 4, 256),
            .cta_info = try arena.alloc(max_tiles * @sizeOf(abi.Hix2MoeCtaInfo), 256),
            .num_ctas = try arena.alloc(64, 256),
            .cta_hist = try arena.alloc(MOE_SORT_MAX_CTAS * MOE_SORT_MAX_LOCAL_EXP * 4, 256),
            .groups = try arena.alloc(128 * @sizeOf(abi.Hix2MoeUniqueGroup), 256),
            .num_uniq = try arena.alloc(64, 256),
        };
    }
};

pub fn estimateDenseScratchBytes(max_batch: u32, max_k: u32) usize {
    const mb: usize = max_batch;
    const k: usize = max_k;
    const blk = mb * ((k + 127) / 128);
    return align256(mb * k) + align256(blk * 4) + align256(blk * 4) + 1024;
}

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

inline fn f32ToBf16Rne(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    const lsb: u32 = (bits >> 16) & 1;
    const rounding_bias: u32 = 0x7FFF + lsb;
    return @truncate((bits +% rounding_bias) >> 16);
}

fn f32SliceToBf16(src: []const f32, dst: []u16) void {
    std.debug.assert(src.len == dst.len);
    for (src, dst) |v, *o| o.* = f32ToBf16Rne(v);
}

fn sliceToShard(row_start: u32, row_count: u32, col_start: u32, col_count: u32, n_full: u32, k_full: u32) !fitq.QuantBlobShard {
    const rows_partial = row_count != 0 and !(row_start == 0 and row_count == n_full);
    const cols_partial = col_count != 0 and !(col_start == 0 and col_count == k_full);
    if (rows_partial and cols_partial) return error.UnsupportedFitq2Slice;
    if (rows_partial) return .{ .row_shard = .{ .row_lo = row_start, .row_count = row_count } };
    if (cols_partial) return .{ .k_shard = .{ .k_lo = col_start, .k_slice = col_count } };
    return .full;
}

fn resolveProjPlan(
    src: *const fitq.Fitq2Source,
    name: []const u8,
    row_start: u32,
    row_count: u32,
    col_start: u32,
    col_count: u32,
) !fitq.ResolvedMatrixPlan {
    const meta = try src.lookupMeta(name);
    switch (meta.kind) {
        .@"packed", .plain8 => {},
        else => return error.UnexpectedFitq2Kind,
    }
    if (meta.rank != 2) return error.InvalidFitqShape;
    const n_full: u32 = @intCast(meta.shape[0]);
    const k_full: u32 = @intCast(meta.shape[1]);
    const shard = try sliceToShard(row_start, row_count, col_start, col_count, n_full, k_full);
    const plan = try fitq.ResolvedMatrixPlan.resolve(meta, shard, fitq.v2_codec_opts);
    if (plan.needs_reencode_plain8) return error.UnsupportedFitq2Rotation;
    return plan;
}

fn matPlanArenaBytes(p: *const fitq.ResolvedMatrixPlan) usize {
    return align256(p.qdataLen()) + align256(p.effScaleLen()) + align256(p.signInLen()) +
        align256(p.outSignsLen()) + align256(@sizeOf(abi.Hix2FitqDesc)) + 256;
}

fn uploadProj(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const fitq.Fitq2Source,
    sign_cache: *fitq.SignCache,
    name: []const u8,
    row_start: u32,
    row_count: u32,
    col_start: u32,
    col_count: u32,
) !Projection {
    const plan = try resolveProjPlan(src, name, row_start, row_count, col_start, col_count);
    const desc = try fitq.uploadMatrixPlan(
        fitq.Fitq2Source,
        allocator,
        device,
        arena,
        src,
        sign_cache,
        fitq.v2_codec_opts,
        name,
        &plan,
        null,
    );
    const desc_sl = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);
    return .{ .desc = desc, .desc_va = desc_sl.va };
}

fn uploadExactFull(
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    c: *const fitq2_mod.Container,
    name: []const u8,
) !u64 {
    const rec = try c.index().lookup(name, null);
    if (rec.kind != .exact) return error.UnexpectedFitq2Kind;
    const sl = try arena.allocUpload(device, rec.parts.data, 256);
    return sl.va;
}

fn uploadExactConcat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    c: *const fitq2_mod.Container,
    names: []const []const u8,
) !u64 {
    var total: usize = 0;
    for (names) |nm| {
        const rec = try c.index().lookup(nm, null);
        if (rec.kind != .exact) return error.UnexpectedFitq2Kind;
        total += rec.parts.data.len;
    }
    const buf = try allocator.alloc(u8, total);
    defer allocator.free(buf);
    var off: usize = 0;
    for (names) |nm| {
        const rec = try c.index().lookup(nm, null);
        @memcpy(buf[off .. off + rec.parts.data.len], rec.parts.data);
        off += rec.parts.data.len;
    }
    const sl = try arena.allocUpload(device, buf, 256);
    return sl.va;
}

/// Uploads a slice `[start .. start + count)` of a 1D F32 or BF16 exact tensor as F32.
/// Handles mixed F32/BF16 `learnable_sink_param` across layers in `Hy4.1-flash-FITQ2`.
fn uploadExactSliceAsF32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    c: *const fitq2_mod.Container,
    name: []const u8,
    start: usize,
    count: usize,
) !u64 {
    const rec = try c.index().lookup(name, null);
    if (rec.kind != .exact) return error.UnexpectedFitq2Kind;
    const dt = rec.dtype orelse return error.BadDType;
    const out = try allocator.alloc(f32, count);
    defer allocator.free(out);
    switch (dt) {
        .F32 => {
            if (rec.parts.data.len < (start + count) * 4) return error.TensorSliceOutOfBounds;
            for (0..count) |i| {
                const raw = std.mem.readInt(u32, rec.parts.data[(start + i) * 4 ..][0..4], .little);
                out[i] = @bitCast(raw);
            }
        },
        .BF16 => {
            if (rec.parts.data.len < (start + count) * 2) return error.TensorSliceOutOfBounds;
            for (0..count) |i| {
                const raw = std.mem.readInt(u16, rec.parts.data[(start + i) * 2 ..][0..2], .little);
                out[i] = @bitCast(@as(u32, raw) << 16);
            }
        },
        .F16 => {
            if (rec.parts.data.len < (start + count) * 2) return error.TensorSliceOutOfBounds;
            for (0..count) |i| {
                const raw = std.mem.readInt(u16, rec.parts.data[(start + i) * 2 ..][0..2], .little);
                out[i] = fitq_mod.f16ToF32(raw);
            }
        },
        else => return error.UnsupportedSinkDtype,
    }
    const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(out), 256);
    return sl.va;
}

fn uploadExactRowSlice2D(
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    c: *const fitq2_mod.Container,
    name: []const u8,
    row_start: usize,
    row_count: usize,
) !u64 {
    const rec = try c.index().lookup(name, null);
    if (rec.kind != .exact or rec.rank != 2) return error.UnexpectedFitq2Kind;
    const dt = rec.dtype orelse return error.BadDType;
    const elem_bytes: usize = switch (dt) {
        .BF16, .F16 => 2,
        .F32 => 4,
        else => return error.BadDType,
    };
    const rows = rec.shape[0];
    const cols = rec.shape[1];
    if (row_start + row_count > rows) return error.TensorSliceOutOfBounds;
    const off = row_start * cols * elem_bytes;
    const len = row_count * cols * elem_bytes;
    const sl = try arena.allocUpload(device, rec.parts.data[off .. off + len], 256);
    return sl.va;
}

fn uploadExactColSlice2D(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    c: *const fitq2_mod.Container,
    name: []const u8,
    col_start: usize,
    col_count: usize,
) !u64 {
    const rec = try c.index().lookup(name, null);
    if (rec.kind != .exact or rec.rank != 2) return error.UnexpectedFitq2Kind;
    const dt = rec.dtype orelse return error.BadDType;
    const elem_bytes: usize = switch (dt) {
        .BF16, .F16 => 2,
        .F32 => 4,
        else => return error.BadDType,
    };
    const rows = rec.shape[0];
    const cols = rec.shape[1];
    if (col_start + col_count > cols) return error.TensorSliceOutOfBounds;
    const src_stride = cols * elem_bytes;
    const dst_stride = col_count * elem_bytes;
    const col_off = col_start * elem_bytes;
    const buf = try allocator.alloc(u8, rows * dst_stride);
    defer allocator.free(buf);
    for (0..rows) |r| {
        const s0 = r * src_stride + col_off;
        @memcpy(buf[r * dst_stride ..][0..dst_stride], rec.parts.data[s0 .. s0 + dst_stride]);
    }
    const sl = try arena.allocUpload(device, buf, 256);
    return sl.va;
}

fn readExactScalarF32(c: *const fitq2_mod.Container, name: []const u8) !f32 {
    const rec = try c.index().lookup(name, null);
    if (rec.kind != .exact) return error.UnexpectedFitq2Kind;
    const dt = rec.dtype orelse return error.BadDType;
    return switch (dt) {
        .F32 => blk: {
            if (rec.parts.data.len < 4) return error.InvalidScalarTensor;
            break :blk @bitCast(std.mem.readInt(u32, rec.parts.data[0..4], .little));
        },
        .BF16 => blk: {
            if (rec.parts.data.len < 2) return error.InvalidScalarTensor;
            break :blk @bitCast(@as(u32, std.mem.readInt(u16, rec.parts.data[0..2], .little)) << 16);
        },
        .F16 => blk: {
            if (rec.parts.data.len < 2) return error.InvalidScalarTensor;
            break :blk fitq_mod.f16ToF32(std.mem.readInt(u16, rec.parts.data[0..2], .little));
        },
        else => return error.InvalidScalarTensor,
    };
}

/// Decodes a TP row slice `[row_start .. row_start + row_count)` of an `int8row`
/// embedding matrix straight into BF16 and uploads to the arena.
fn uploadInt8RowSliceAsBf16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    c: *const fitq2_mod.Container,
    name: []const u8,
    row_start: usize,
    row_count: usize,
) !u64 {
    const rec = try c.index().lookup(name, null);
    if (rec.kind != .int8row or rec.rank != 2) return error.UnexpectedFitq2Kind;
    const rows = rec.shape[0];
    const cols = rec.shape[1];
    if (row_start + row_count > rows) return error.TensorSliceOutOfBounds;
    const u8_bytes = rec.parts.u8;
    const scale_bytes = rec.parts.scale;
    const scale_is_f32 = if (scale_bytes.len == rows * 4)
        true
    else if (scale_bytes.len == rows * 2)
        false
    else
        return error.InvalidFitqShape;

    const bf16_buf = try allocator.alloc(u16, row_count * cols);
    defer allocator.free(bf16_buf);
    for (0..row_count) |dr| {
        const r = row_start + dr;
        const sc: f32 = if (scale_is_f32)
            @bitCast(std.mem.readInt(u32, scale_bytes[r * 4 ..][0..4], .little))
        else
            fitq_mod.f16ToF32(std.mem.readInt(u16, scale_bytes[r * 2 ..][0..2], .little));
        const src_row = u8_bytes[r * cols ..][0..cols];
        const dst_row = bf16_buf[dr * cols ..][0..cols];
        for (src_row, dst_row) |uv, *ov| {
            const q_i: i32 = @as(i32, uv) - 128;
            ov.* = f32ToBf16Rne(@as(f32, @floatFromInt(q_i)) * sc);
        }
    }
    const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(bf16_buf), 256);
    return sl.va;
}

/// Decodes a `plain8` or `packed` FITQ2 matrix (handling both `rot_in` and `rot_out`)
/// to original-basis BF16, slices rows `[row_start .. row_start + row_count)`, and uploads.
fn uploadDecodedRowSliceAsBf16(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    src: *const fitq.Fitq2Source,
    name: []const u8,
    row_start: usize,
    row_count: usize,
) !u64 {
    const meta = try src.lookupMeta(name);
    if (meta.kind == .exact) {
        const c = src.c_opt orelse return error.InvalidFitqShape;
        const rec = try c.index().lookup(name, null);
        if (rec.rank != 2 or (rec.dtype orelse return error.BadDType) != .BF16) return error.UnexpectedFitq2Kind;
        const cols = rec.shape[1];
        if (row_start + row_count > rec.shape[0]) return error.TensorSliceOutOfBounds;
        const off = row_start * cols * 2;
        const len = row_count * cols * 2;
        const sl = try arena.allocUpload(device, rec.parts.data[off .. off + len], 256);
        return sl.va;
    }
    const cols: usize = meta.shape[1];
    const full_f32 = try src.decodeToF32AllocFast(allocator, name);
    defer allocator.free(full_f32);
    if (row_start + row_count > meta.shape[0]) return error.TensorSliceOutOfBounds;
    const bf16_buf = try allocator.alloc(u16, row_count * cols);
    defer allocator.free(bf16_buf);
    f32SliceToBf16(full_f32[row_start * cols .. (row_start + row_count) * cols], bf16_buf);
    const sl = try arena.allocUpload(device, std.mem.sliceAsBytes(bf16_buf), 256);
    return sl.va;
}

/// Estimates exact per-rank resident VRAM bytes for a FITQ 2.0 `Hy4.1` checkpoint
/// directly from its header (no shard payload read).
pub fn estimateFitq2RankResidentBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    cfg: *const hy_cfg.Hy41Config,
    plan: *const hy_weights.TpEpShardPlan,
    load_dfly: bool,
) !u64 {
    var hdr = try fitq2_mod.readHeader(allocator, io, fitq.fitq2DirPath(model_dir), null);
    defer hdr.deinit();
    const src = fitq.Fitq2Source{ .head = &hdr.head };

    var total: u64 = 0;
    const tp = plan.tp_world;
    const rank = plan.tp_rank;

    // Decoded BF16 embed_tokens slice + final_norm + hc_head
    total += @as(u64, plan.local_vocab_count) * cfg.hidden_size * 2;
    total += @as(u64, cfg.hidden_size) * 2 + 16 * 1024 * 1024; // norms + hc_head slack

    // FITQ2 lm_head slice
    var kb: [160]u8 = undefined;
    {
        const mp = try resolveProjPlan(&src, "lm_head.weight", plan.local_vocab_start, plan.local_vocab_count, 0, 0);
        total += matPlanArenaBytes(&mp);
    }

    for (0..cfg.num_hidden_layers) |li| {
        const is_sp = cfg.isSparseLayer(li);
        const n_heads = cfg.numHeads(li);
        const local_h: u32 = n_heads / tp;
        const head_start: u32 = rank * local_h;
        const q_dim = cfg.qkHeadDim();
        const v_dim = cfg.v_head_dim;

        // Decoded BF16 kv_b_proj slice
        total += align256(@as(usize, local_h) * (cfg.qk_nope_head_dim + v_dim) * cfg.kv_lora_rank * 2);

        // FITQ2 attention projections
        const qb = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.q_b_proj.weight"), head_start * q_dim, local_h * q_dim, 0, 0);
        const lg = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.linear_gate.weight"), head_start * v_dim, local_h * v_dim, 0, 0);
        const op = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.o_proj.weight"), 0, 0, head_start * v_dim, local_h * v_dim);
        total += matPlanArenaBytes(&qb) + matPlanArenaBytes(&lg) + matPlanArenaBytes(&op);

        // Exact q_a, kv_a, norms, ihc, sink, indexer
        total += @as(u64, cfg.hidden_size) * (cfg.q_lora_rank + cfg.kvCacheDim()) * 2;
        if (is_sp) total += 24 * 1024 * 1024;
        total += 4 * 1024 * 1024;

        if (cfg.layer_mlp[li] == .dense) {
            const di_s: u32 = rank * plan.local_dense_inter;
            const g = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.gate_proj.weight"), di_s, plan.local_dense_inter, 0, 0);
            const u = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.up_proj.weight"), di_s, plan.local_dense_inter, 0, 0);
            const d = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.down_proj.weight"), 0, 0, di_s, plan.local_dense_inter);
            total += matPlanArenaBytes(&g) + matPlanArenaBytes(&u) + matPlanArenaBytes(&d);
        } else {
            const rdn = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.routed_expert_down_proj.weight"), 0, 0, 0, 0);
            const rup = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.routed_expert_up_proj.weight"), 0, 0, 0, 0);
            const sh_s: u32 = rank * plan.local_shared_inter;
            const sg = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.shared_experts.gate_proj.weight"), sh_s, plan.local_shared_inter, 0, 0);
            const su = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.shared_experts.up_proj.weight"), sh_s, plan.local_shared_inter, 0, 0);
            const sd = try resolveProjPlan(&src, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.shared_experts.down_proj.weight"), 0, 0, sh_s, plan.local_shared_inter);
            total += matPlanArenaBytes(&rdn) + matPlanArenaBytes(&rup) + matPlanArenaBytes(&sg) + matPlanArenaBytes(&su) + matPlanArenaBytes(&sd);

            // Striped EP routed experts (global = local * ep_world + ep_rank)
            for (0..plan.local_expert_count) |local_e| {
                const gid: usize = local_e * plan.ep_world + plan.ep_rank;
                const gu_name = try std.fmt.bufPrint(&kb, "model.layers.{d}.mlp.experts.{d}.gate_up", .{ li, gid });
                const gu_mp = try resolveProjPlan(&src, gu_name, 0, 0, 0, 0);
                total += matPlanArenaBytes(&gu_mp);
                const dn_name = try std.fmt.bufPrint(&kb, "model.layers.{d}.mlp.experts.{d}.down", .{ li, gid });
                const dn_mp = try resolveProjPlan(&src, dn_name, 0, 0, 0, 0);
                total += matPlanArenaBytes(&dn_mp);
            }
            total += align256(@as(usize, plan.local_expert_count) * @sizeOf(abi.Hix2FitqDesc) * 2);
        }

        // Decoded BF16 Engram dense projections (4 Engram layers * 5 * [3072, 1536] * 2)
        if (cfg.engramSlotForLayer(li) != null) {
            total += 5 * @as(u64, cfg.hidden_size) * cfg.routed_expert_hidden_size * 2 + 4 * 1024 * 1024;
        }
    }

    // Exact BF16 DFly2.1 drafter budget (5 dense layers + fusion + logit_correction + confidence).
    if (load_dfly) {
        const H: u64 = cfg.hidden_size;
        const local_h: u64 = cfg.sparse_num_heads / tp;
        const qk_d: u64 = cfg.qkHeadDim();
        const v_d: u64 = cfg.v_head_dim;
        const df_i: u64 = plan.local_dfly_inter;
        const per_layer_b: u64 =
            (H * cfg.q_lora_rank + H * cfg.kvCacheDim()) * 2 + // q_a, kv_a (replicated)
            (local_h * (cfg.qk_nope_head_dim + v_d) * cfg.kv_lora_rank) * 2 + // kv_b
            (local_h * qk_d * cfg.q_lora_rank) * 2 + // q_b
            (local_h * v_d * H) * 2 + // linear_gate
            (H * local_h * v_d) * 2 + // o_proj
            (2 * df_i * H + H * df_i) * 2 + // mlp gate/up/down
            2 * 1024 * 1024; // norms + sink + alignment slack
        const lc_inter: u64 = cfg.dfly.logit_correction_intermediate_size;
        const local_lc_inter: u64 = if (plan.tp_world > 1 and lc_inter % plan.tp_world == 0) lc_inter / plan.tp_world else lc_inter;
        const lc_rank: u64 = cfg.dfly.logit_correction_rank;
        const top_b: u64 =
            (H * 2 * H) * 2 + // eh_proj
            (2 * local_lc_inter * 2 * H + lc_rank * local_lc_inter) * 2 + // lc gate/up/down (TP-sharded)
            (@as(u64, plan.local_vocab_count) * lc_rank) * 2 + // lc out_proj (TP-sharded)
            4 * 1024 * 1024; // norms, gates, conf_head, slot_scale, slack
        total += @as(u64, cfg.dfly.num_hidden_layers) * per_layer_b + top_b;
    }

    // 256 MiB alignment/sign/misc slack
    return total + 256 * 1024 * 1024;
}

/// Loads a `Hy4.1-flash` FITQ 2.0 checkpoint directly into `Hy41Weights` + `Hy41Fitq2Weights`.
pub fn loadFitq2IntoWeights(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    model_dir: []const u8,
    cfg: hy_cfg.Hy41Config,
    plan: hy_weights.TpEpShardPlan,
    load_dfly: bool,
    extra_arena_bytes: usize,
) !hy_weights.Hy41Weights {
    const arena_bytes_u64 = (try estimateFitq2RankResidentBytes(allocator, io, model_dir, &cfg, &plan, load_dfly)) + extra_arena_bytes;
    var arena = try arena_mod.VramArena.init(device, dev_idx, @intCast(arena_bytes_u64), mem_kind);
    errdefer arena.deinit(device);

    const layers = try allocator.alloc(hy_weights.Hy41LayerVAs, cfg.num_hidden_layers);
    errdefer allocator.free(layers);
    @memset(layers, .{});

    const f2_layers = try allocator.alloc(Hy41Fitq2Layer, cfg.num_hidden_layers);
    errdefer allocator.free(f2_layers);
    @memset(f2_layers, .{});

    const dir_path = fitq.fitq2DirPath(model_dir);
    var container = try fitq2_mod.open(allocator, io, dir_path, .{
        .check_config = true,
        .verify_payload = false,
    });
    defer container.close();
    const src = fitq.Fitq2Source{ .head = &container.head, .c_opt = &container, .dir_path = dir_path };

    var sign_cache = fitq.SignCache.init(allocator);
    defer sign_cache.deinit();

    var weights = hy_weights.Hy41Weights{
        .allocator = allocator,
        .device = device,
        .arena = arena,
        .config = cfg,
        .plan = plan,
        .layers = layers,
    };
    errdefer weights.arena = null; // arena cleaned by errdefer above

    const a_ptr = &weights.arena.?;
    const tp = plan.tp_world;
    const rank = plan.tp_rank;

    // Top-level embed (int8row -> BF16), lm_head (FITQ2 fq6), final_norm, hc_head.
    weights.embed_tokens_va = try uploadInt8RowSliceAsBf16(allocator, device, a_ptr, &container, hy_weights.TensorNames.embed_tokens, plan.local_vocab_start, plan.local_vocab_count);
    const lm_head_proj = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, hy_weights.TensorNames.lm_head, plan.local_vocab_start, plan.local_vocab_count, 0, 0);
    weights.lm_head_va = lm_head_proj.desc_va;
    weights.final_norm_va = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.final_norm);
    weights.hc_head_fn_va = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.hc_head_fn);
    weights.hc_head_base_va = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.hc_head_base);
    weights.hc_head_scale_va = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.hc_head_scale);

    var kb: [160]u8 = undefined;
    for (0..cfg.num_hidden_layers) |li| {
        var lv = &weights.layers[li];
        var fl = &f2_layers[li];
        const is_sp = cfg.isSparseLayer(li);
        const n_heads = cfg.numHeads(li);
        const local_h: u32 = n_heads / tp;
        const head_start: u32 = rank * local_h;
        const q_dim = cfg.qkHeadDim();
        const v_dim = cfg.v_head_dim;
        lv.is_fp8_attn = false;
        lv.has_indexer = is_sp;

        // iHC (F32)
        lv.hc_attn_fn = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "hc_attn_layer.hc_pre.hc_fn"));
        lv.hc_attn_base = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "hc_attn_layer.hc_pre.hc_base"));
        lv.hc_attn_scale = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "hc_attn_layer.hc_pre.hc_scale"));
        lv.hc_mlp_fn = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "hc_mlp_layer.hc_pre.hc_fn"));
        lv.hc_mlp_base = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "hc_mlp_layer.hc_pre.hc_base"));
        lv.hc_mlp_scale = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "hc_mlp_layer.hc_pre.hc_scale"));

        // Norms (BF16)
        lv.input_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "input_layernorm.weight"));
        lv.post_proj_norm = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.post_proj_norm.weight"));
        lv.post_attn_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "post_attention_layernorm.weight"));
        lv.q_a_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.q_a_layernorm.weight"));
        lv.kv_a_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.kv_a_layernorm.weight"));

        // MLA attention: exact q_a/kv_a, decoded BF16 kv_b_proj slice, FITQ2 q_b/linear_gate/o_proj
        lv.q_a_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.q_a_proj.weight"));
        lv.kv_a_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.kv_a_proj_with_mqa.weight"));
        lv.kv_b_proj = try uploadDecodedRowSliceAsBf16(
            allocator,
            device,
            a_ptr,
            &src,
            try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.kv_b_proj.weight"),
            @as(usize, head_start) * (cfg.qk_nope_head_dim + v_dim),
            @as(usize, local_h) * (cfg.qk_nope_head_dim + v_dim),
        );
        fl.q_b_proj = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.q_b_proj.weight"), head_start * q_dim, local_h * q_dim, 0, 0);
        fl.linear_gate = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.linear_gate.weight"), head_start * v_dim, local_h * v_dim, 0, 0);
        fl.o_proj = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.o_proj.weight"), 0, 0, head_start * v_dim, local_h * v_dim);
        // Mixed F32/BF16 learnable_sink_param across layers -> always upload as F32.
        lv.learnable_sink_f32 = try uploadExactSliceAsF32(
            allocator,
            device,
            a_ptr,
            &container,
            try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.learnable_sink_param"),
            head_start,
            local_h,
        );

        // Compressed Indexer (12 sparse layers, exact replicated).
        if (is_sp) {
            lv.idx_q_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.query_projection.weight"));
            lv.idx_tk_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.token_key_projection.weight"));
            lv.idx_tk_norm = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.token_key_norm.weight"));
            lv.idx_val_proj_f32 = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.key_value_projection.weight"));
            lv.idx_gate_proj_f32 = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.key_gate_projection.weight"));
            lv.idx_ape_f32 = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.intra_group_ape"));
            lv.idx_key_norm_f32 = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.key_norm.weight"));
            lv.idx_head_w_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "self_attn.compressed_indexer.head_weight_projection.weight"));
        }

        // Dense MLP (L0) or LatentMoE (L1..41).
        if (cfg.layer_mlp[li] == .dense) {
            fl.is_dense = true;
            const di_s: u32 = rank * plan.local_dense_inter;
            fl.dense_gate = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.gate_proj.weight"), di_s, plan.local_dense_inter, 0, 0);
            fl.dense_up = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.up_proj.weight"), di_s, plan.local_dense_inter, 0, 0);
            fl.dense_down = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.down_proj.weight"), 0, 0, di_s, plan.local_dense_inter);
            lv.post_mlp_norm = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.post_fc2_norm.weight"));
        } else {
            fl.is_dense = false;
            fl.routed_down_proj = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.routed_expert_down_proj.weight"), 0, 0, 0, 0);
            fl.routed_up_proj = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.routed_expert_up_proj.weight"), 0, 0, 0, 0);
            lv.router_w = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.gate.weight"));
            lv.router_bias_f32 = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.gate.e_score_correction_bias"));
            const sh_s: u32 = rank * plan.local_shared_inter;
            fl.shared_gate = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.shared_experts.gate_proj.weight"), sh_s, plan.local_shared_inter, 0, 0);
            fl.shared_up = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.shared_experts.up_proj.weight"), sh_s, plan.local_shared_inter, 0, 0);
            fl.shared_down = try uploadProj(allocator, device, a_ptr, &src, &sign_cache, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.shared_experts.down_proj.weight"), 0, 0, sh_s, plan.local_shared_inter);
            lv.post_mlp_norm = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "mlp.combine_output_norm.weight"));

            // Striped EP routed experts (global = local * ep_world + ep_rank).
            const gu_descs = try allocator.alloc(abi.Hix2FitqDesc, plan.local_expert_count);
            defer allocator.free(gu_descs);
            const dn_descs = try allocator.alloc(abi.Hix2FitqDesc, plan.local_expert_count);
            defer allocator.free(dn_descs);
            var gu_codes: u32 = 0;
            var dn_codes: u32 = 0;
            for (0..plan.local_expert_count) |local_e| {
                const gid: usize = local_e * plan.ep_world + plan.ep_rank;
                const gu_name = try std.fmt.bufPrint(&kb, "model.layers.{d}.mlp.experts.{d}.gate_up", .{ li, gid });
                const gu_plan = try resolveProjPlan(&src, gu_name, 0, 0, 0, 0);
                gu_descs[local_e] = try fitq.uploadMatrixPlan(fitq.Fitq2Source, allocator, device, a_ptr, &src, &sign_cache, fitq.v2_codec_opts, gu_name, &gu_plan, null);
                gu_codes |= @as(u32, 1) << @intCast(gu_descs[local_e].code);

                const dn_name = try std.fmt.bufPrint(&kb, "model.layers.{d}.mlp.experts.{d}.down", .{ li, gid });
                const dn_plan = try resolveProjPlan(&src, dn_name, 0, 0, 0, 0);
                dn_descs[local_e] = try fitq.uploadMatrixPlan(fitq.Fitq2Source, allocator, device, a_ptr, &src, &sign_cache, fitq.v2_codec_opts, dn_name, &dn_plan, null);
                dn_codes |= @as(u32, 1) << @intCast(dn_descs[local_e].code);
            }
            const gu_sl = try a_ptr.allocUpload(device, std.mem.sliceAsBytes(gu_descs), 64);
            const dn_sl = try a_ptr.allocUpload(device, std.mem.sliceAsBytes(dn_descs), 64);
            fl.gate_up_descs_va = gu_sl.va;
            fl.down_descs_va = dn_sl.va;
            fl.gate_up_codes = gu_codes;
            fl.down_codes = dn_codes;
            fl.gate_up_sign_in_va = gu_descs[0].sign_in_va;
            fl.gate_up_rot_in = gu_descs[0].rot_in;
        }

        // Engram dense projections (decoded plain8 -> BF16) and exact norms/biases/scales.
        if (cfg.engramSlotForLayer(li)) |slot| {
            lv.has_engram = true;
            lv.engram_slot = @intCast(slot);
            var hn_buf: [16][160]u8 = undefined;
            var hn_names: [16][]const u8 = undefined;
            for (0..16) |h| {
                hn_names[h] = try std.fmt.bufPrint(&hn_buf[h], "model.layers.{d}.engram_layer.lookup_per_head_norms.{d}.weight", .{ li, h });
            }
            lv.engram.lookup_head_norms_bf16 = try uploadExactConcat(allocator, device, a_ptr, &container, &hn_names);
            var nk_buf: [4][160]u8 = undefined;
            var nk_names: [4][]const u8 = undefined;
            var nq_buf: [4][160]u8 = undefined;
            var nq_names: [4][]const u8 = undefined;
            var hs_buf: [4][160]u8 = undefined;
            var hs_names: [4][]const u8 = undefined;
            for (0..4) |c| {
                const kp_w = try std.fmt.bufPrint(&kb, "model.layers.{d}.engram_layer.key_projs.{d}.weight", .{ li, c });
                lv.engram.key_projs_w[c] = try uploadDecodedRowSliceAsBf16(allocator, device, a_ptr, &src, kp_w, 0, cfg.hidden_size);
                const kp_b = try std.fmt.bufPrint(&kb, "model.layers.{d}.engram_layer.key_projs.{d}.bias", .{ li, c });
                lv.engram.key_projs_b[c] = try uploadExactFull(device, a_ptr, &container, kp_b);
                nk_names[c] = try std.fmt.bufPrint(&nk_buf[c], "model.layers.{d}.engram_layer.norm_key.{d}.weight", .{ li, c });
                nq_names[c] = try std.fmt.bufPrint(&nq_buf[c], "model.layers.{d}.engram_layer.norm_query.{d}.weight", .{ li, c });
                hs_names[c] = try std.fmt.bufPrint(&hs_buf[c], "model.layers.{d}.engram_layer.unified_per_hc_scales.{d}", .{ li, c });
            }
            lv.engram.value_proj_w = try uploadDecodedRowSliceAsBf16(allocator, device, a_ptr, &src, try hy_weights.TensorNames.layerKey(&kb, li, "engram_layer.value_proj.weight"), 0, cfg.hidden_size);
            lv.engram.value_proj_b = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "engram_layer.value_proj.bias"));
            lv.engram.norm_key_bf16 = try uploadExactConcat(allocator, device, a_ptr, &container, &nk_names);
            lv.engram.norm_query_bf16 = try uploadExactConcat(allocator, device, a_ptr, &container, &nq_names);
            lv.engram.hc_scales_bf16 = try uploadExactConcat(allocator, device, a_ptr, &container, &hs_names);
            lv.engram.pre_gamma_bf16 = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.layerKey(&kb, li, "engram_layer.unified_pre_gamma"));
        }
    }

    // Exact BF16 DFly2.1 drafter (reuses target FITQ2 lm_head when dfly_has_own_lm_head == false).
    if (load_dfly) {
        const local_h: usize = cfg.sparse_num_heads / tp;
        const head_start: usize = @as(usize, rank) * local_h;
        const qk_d: usize = cfg.qkHeadDim();
        const v_d: usize = cfg.v_head_dim;
        const df_i_s: usize = @as(usize, rank) * plan.local_dfly_inter;
        const df_i_n: usize = plan.local_dfly_inter;
        for (0..cfg.dfly.num_hidden_layers) |dl| {
            var dv = &weights.dfly.layers[dl];
            dv.input_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "input_layernorm.weight"));
            dv.post_attn_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "post_attention_layernorm.weight"));
            dv.post_proj_norm = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.post_proj_norm.weight"));
            dv.q_a_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_a_layernorm.weight"));
            dv.kv_a_ln = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.kv_a_layernorm.weight"));
            dv.q_a_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_a_proj.weight"));
            dv.kv_a_proj = try uploadExactFull(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.kv_a_proj_with_mqa.weight"));
            dv.kv_b_proj = try uploadExactRowSlice2D(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.kv_b_proj.weight"), head_start * (cfg.qk_nope_head_dim + v_d), local_h * (cfg.qk_nope_head_dim + v_d));
            dv.q_b_proj = try uploadExactRowSlice2D(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.q_b_proj.weight"), head_start * qk_d, local_h * qk_d);
            dv.linear_gate = try uploadExactRowSlice2D(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.linear_gate.weight"), head_start * v_d, local_h * v_d);
            dv.o_proj = try uploadExactColSlice2D(allocator, device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.o_proj.weight"), head_start * v_d, local_h * v_d);
            dv.learnable_sink_f32 = try uploadExactSliceAsF32(allocator, device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "self_attn.learnable_sink_param"), head_start, local_h);
            dv.mlp_gate = try uploadExactRowSlice2D(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "mlp.gate_proj.weight"), df_i_s, df_i_n);
            dv.mlp_up = try uploadExactRowSlice2D(device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "mlp.up_proj.weight"), df_i_s, df_i_n);
            dv.mlp_down = try uploadExactColSlice2D(allocator, device, a_ptr, &container, try hy_weights.TensorNames.dflyLayerKey(&kb, dl, "mlp.down_proj.weight"), df_i_s, df_i_n);
        }
        weights.dfly.final_norm = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_final_norm);
        weights.dfly.eh_proj = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_mtp_eh_proj);
        weights.dfly.enorm = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_mtp_enorm);
        weights.dfly.hnorm = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_mtp_hnorm);
        weights.dfly.gate0 = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_mtp_gate0);
        weights.dfly.gate1 = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_mtp_gate1);
        weights.dfly.gate2 = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_mtp_gate2);
        weights.dfly.lc_hidden_norm = try uploadExactFull(device, a_ptr, &container, "model.dfly_layers.logit_correction.hidden_norm.weight");
        weights.dfly.lc_embed_norm = try uploadExactFull(device, a_ptr, &container, "model.dfly_layers.logit_correction.embed_norm.weight");
        const lc_inter: usize = cfg.dfly.logit_correction_intermediate_size;
        if (plan.tp_world > 1 and lc_inter % plan.tp_world == 0) {
            const local_lc_inter: usize = lc_inter / plan.tp_world;
            const lc_start: usize = @as(usize, plan.tp_rank) * local_lc_inter;
            weights.dfly.lc_gate_bf16 = try uploadExactRowSlice2D(device, a_ptr, &container, "model.dfly_layers.logit_correction.gate_proj.weight", lc_start, local_lc_inter);
            weights.dfly.lc_up_bf16 = try uploadExactRowSlice2D(device, a_ptr, &container, "model.dfly_layers.logit_correction.up_proj.weight", lc_start, local_lc_inter);
            weights.dfly.lc_down_bf16 = try uploadExactColSlice2D(allocator, device, a_ptr, &container, "model.dfly_layers.logit_correction.down_proj.weight", lc_start, local_lc_inter);
        } else {
            weights.dfly.lc_gate_bf16 = try uploadExactFull(device, a_ptr, &container, "model.dfly_layers.logit_correction.gate_proj.weight");
            weights.dfly.lc_up_bf16 = try uploadExactFull(device, a_ptr, &container, "model.dfly_layers.logit_correction.up_proj.weight");
            weights.dfly.lc_down_bf16 = try uploadExactFull(device, a_ptr, &container, "model.dfly_layers.logit_correction.down_proj.weight");
        }
        weights.dfly.lc_out_bf16 = try uploadExactRowSlice2D(device, a_ptr, &container, "model.dfly_layers.logit_correction.out_proj.weight", plan.local_vocab_start, plan.local_vocab_count);
        weights.dfly.lc_slot_scale = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_lc_slot_scale);
        weights.dfly.conf_w = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_conf_w);
        weights.dfly.conf_b = try uploadExactFull(device, a_ptr, &container, hy_weights.TensorNames.dfly_conf_b);
        weights.dfly.conf_bias_f32 = try readExactScalarF32(&container, hy_weights.TensorNames.dfly_conf_b);
        weights.dfly.is_bf16 = true;
        weights.dfly.loaded = true;
    }

    weights.fitq2 = .{
        .allocator = allocator,
        .lm_head = lm_head_proj,
        .layers = f2_layers,
        .packed_ep_mod = packEpMod(cfg.n_routed_experts, plan.ep_world, plan.ep_rank),
    };
    weights.uploaded_bytes = a_ptr.usedBytes();
    return weights;
}

/// Attaches shared per-rank 2-pass prefill & multi-row verify dispatch options to every dense FITQ2 projection.
pub fn attachFastProjectionScratch(f2: *Hy41Fitq2Weights, twopass_va: u64, twopass_bytes: u64, tp_world: u32) void {
    const cfg_proj = struct {
        fn set(p: *Projection, va: u64, bytes: u64, world: u32) void {
            p.twopass_va = va;
            p.twopass_bytes = bytes;
            p.multi_row_gemv = true;
            p.row_select_world = world;
            p.prefill = .wide;
            p.prefill_tile = .wide;
            p.reuse8 = true;
        }
    }.set;
    for (f2.layers) |*fl| {
        cfg_proj(&fl.q_b_proj, twopass_va, twopass_bytes, tp_world);
        cfg_proj(&fl.linear_gate, twopass_va, twopass_bytes, tp_world);
        cfg_proj(&fl.o_proj, twopass_va, twopass_bytes, tp_world);
        if (fl.is_dense) {
            cfg_proj(&fl.dense_gate, twopass_va, twopass_bytes, tp_world);
            cfg_proj(&fl.dense_up, twopass_va, twopass_bytes, tp_world);
            cfg_proj(&fl.dense_down, twopass_va, twopass_bytes, tp_world);
        } else {
            cfg_proj(&fl.routed_down_proj, twopass_va, twopass_bytes, tp_world);
            cfg_proj(&fl.routed_up_proj, twopass_va, twopass_bytes, tp_world);
            cfg_proj(&fl.shared_gate, twopass_va, twopass_bytes, tp_world);
            cfg_proj(&fl.shared_up, twopass_va, twopass_bytes, tp_world);
            cfg_proj(&fl.shared_down, twopass_va, twopass_bytes, tp_world);
        }
    }
}

/// Expands dense packed FITQ2 projections (fq6/fq5p5) into byte-expanded decode tiles for fast m=2..24 verify.
pub fn expandDensePacked(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    arena: *arena_mod.VramArena,
    kernels: *const fitq.Fitq2Kernels,
    f2: *Hy41Fitq2Weights,
) !usize {
    var count: usize = 0;
    const expand_one = struct {
        fn run(dev: hal.DeviceHAL, queue: hal.QueueHandle, s_ptr: *hal.Signal, a: *arena_mod.VramArena, ks: *const fitq.Fitq2Kernels, p: *Projection) !bool {
            if (p.desc.code == abi.HIX2_FITQ_CODE_V2_PLAIN8) return false;
            const va = try p.expand(dev, queue, s_ptr, a, ks);
            if (va == 0) return false;
            p.byte_desc_va = va;
            return true;
        }
    }.run;
    for (f2.layers) |*fl| {
        if (try expand_one(device, q, sig, arena, kernels, &fl.q_b_proj)) count += 1;
        if (try expand_one(device, q, sig, arena, kernels, &fl.linear_gate)) count += 1;
        if (try expand_one(device, q, sig, arena, kernels, &fl.o_proj)) count += 1;
        if (fl.is_dense) {
            if (try expand_one(device, q, sig, arena, kernels, &fl.dense_gate)) count += 1;
            if (try expand_one(device, q, sig, arena, kernels, &fl.dense_up)) count += 1;
            if (try expand_one(device, q, sig, arena, kernels, &fl.dense_down)) count += 1;
        } else {
            if (try expand_one(device, q, sig, arena, kernels, &fl.routed_down_proj)) count += 1;
            if (try expand_one(device, q, sig, arena, kernels, &fl.routed_up_proj)) count += 1;
            if (try expand_one(device, q, sig, arena, kernels, &fl.shared_gate)) count += 1;
            if (try expand_one(device, q, sig, arena, kernels, &fl.shared_up)) count += 1;
            if (try expand_one(device, q, sig, arena, kernels, &fl.shared_down)) count += 1;
        }
    }
    return count;
}

/// Dispatches high-occupancy Wave32 blk128 quantizer (1 CTA per (kb, row), 0B LDS) when compatible, else fallback.
pub fn submitQuantFast(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_q: ?hal.KernelDesc,
    scratch: ProjScratch,
    x_va: u64,
    sign_in_va: u64,
    rot_in: u32,
    k_cols: u32,
    x_stride: u32,
    m: u32,
    opts: hal.DispatchOpts,
) !void {
    const quant = abi.Hix2FitqQuantA8Blk128Args{
        .x_va = x_va,
        .sign_in_va = sign_in_va,
        .out_i8_va = scratch.activation.va,
        .out_sc_va = scratch.scales.va,
        .out_sum_va = scratch.sums.va,
        .n_rows = m,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .x_stride = x_stride,
        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        ._pad = 0,
    };
    if (fast_q) |fq| {
        if (m >= 1 and m <= 32 and (rot_in <= 1 or rot_in == 128) and k_cols > 0 and (k_cols & 127) == 0) {
            try device.submitKernelEx(q, fq, .{ k_cols / 128, m, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&quant), null, opts);
            return;
        }
    }
    const lds: u32 = if (rot_in > 1024) 16384 else 0;
    try device.submitKernelEx(q, kernels.quant_a8_blk128, .{ m, 1, 1 }, .{ 256, 1, 1 }, lds, std.mem.asBytes(&quant), null, opts);
}

/// Runs only the input Hadamard+INT8 quantization stage of a FITQ2 projection.
pub fn submitProjQuant(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_q: ?hal.KernelDesc,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    m: u32,
    barrier: bool,
) !void {
    try submitQuantFast(device, q, kernels, fast_q, scratch, x_va, proj.desc.sign_in_va, proj.desc.rot_in, proj.desc.k_cols, proj.desc.k_cols, m, .{ .flush_doorbell = false, .barrier = barrier });
}

/// Runs only the matmul stage of a FITQ2 projection (skipping `unrot_out`, optionally skipping input quant).
pub fn submitProjMatmulOnly(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    out_va: u64,
    m: u32,
    skip_quant: bool,
    barrier: bool,
) !void {
    try proj.submitWithOpts(
        device,
        q,
        kernels,
        scratch,
        x_va,
        proj.desc.k_cols,
        out_va,
        proj.desc.r_total,
        m,
        .{ .flush_doorbell = false, .barrier = barrier },
        .{ .skip_quant = skip_quant, .skip_unrot = true, .barrier = barrier },
    );
}

/// High-occupancy Wave32 output Hadamard unrotation (1 CTA per 128-col tile, 0B LDS) when compatible, else fallback.
pub fn submitUnrotFast(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_u: ?hal.KernelDesc,
    proj: Projection,
    out_va: u64,
    m: u32,
    opts: hal.DispatchOpts,
) !void {
    if (proj.desc.rot_out <= 1 or m == 0) return;
    const n = proj.desc.r_total;
    if (fast_u) |fu| {
        if (m <= 32 and proj.desc.rot_out <= 128 and n > 0 and (n & 127) == 0) {
            const unrot = abi.Hix2FitqUnrotOutArgs{
                .y_va = out_va,
                .out_signs_va = proj.desc.out_signs_va,
                .descs_va = 0,
                .eids_va = 0,
                .n_rows = m,
                .n_cols = n,
                .rot_out = proj.desc.rot_out,
                .out_stride = n,
                .expert_mod = 1,
                .is_f32 = 0,
            };
            try device.submitKernelEx(q, fu, .{ n / 128, m, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&unrot), null, opts);
            return;
        }
    }
    try proj.submitUnrot(device, q, kernels, out_va, n, m, opts);
}

/// Returns true when `submitUnrotAddFast` can fuse output unrotation + FP16 residual add.
pub fn canFuseUnrotAddFast(fast_u: ?hal.KernelDesc, proj: Projection, m: u32) bool {
    return fast_u != null and
        m >= 1 and m <= 32 and
        proj.desc.rot_out <= 128 and
        proj.desc.r_total > 0 and
        (proj.desc.r_total & 127) == 0;
}

/// Fused Wave32 output Hadamard unrotation + FP16 residual add (`dst = fp16(unrot(y)) + add`).
/// Caller must ensure `canFuseUnrotAddFast(fast_u, proj, m)` is true.
pub fn submitUnrotAddFast(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    fast_u: hal.KernelDesc,
    proj: Projection,
    y_va: u64,
    add_va: u64,
    dst_va: u64,
    m: u32,
    opts: hal.DispatchOpts,
) !void {
    const n = proj.desc.r_total;
    const unrot = abi.Hix2FitqUnrotOutArgs{
        .y_va = y_va,
        .out_signs_va = proj.desc.out_signs_va,
        .descs_va = add_va,
        .eids_va = dst_va,
        .n_rows = m,
        .n_cols = n,
        .rot_out = proj.desc.rot_out,
        .out_stride = n,
        .expert_mod = 0xFFFF_FFFF,
        .is_f32 = 0,
    };
    try device.submitKernelEx(q, fast_u, .{ n / 128, m, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&unrot), null, opts);
}

/// Runs only the output Hadamard unrotation stage of a FITQ2 projection (no-op if `rot_out <= 1`).
pub fn submitProjUnrot(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_u: ?hal.KernelDesc,
    proj: Projection,
    out_va: u64,
    m: u32,
    barrier: bool,
) !void {
    try submitUnrotFast(device, q, kernels, fast_u, proj, out_va, m, .{ .flush_doorbell = false, .barrier = barrier });
}


fn submitProjPlain8TwoPass(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    xor80_k: hal.KernelDesc,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    out_va: u64,
    m: u32,
    skip_quant: bool,
    want_unrot: bool,
    mm_barrier: bool,
) !bool {
    const k = proj.desc.k_cols;
    const n = proj.desc.r_total;
    if (!skip_quant) {
        try proj.submitQuant(device, q, kernels, scratch, x_va, k, m, .{ .flush_doorbell = false, .barrier = true });
    }
    const k64: u64 = k;
    const full_w_bytes = fitq2_twopass.alignUp256(@as(u64, n) * k64);
    var n_chunk: u32 = n;
    if (full_w_bytes > proj.twopass_bytes) {
        const max_fit: u32 = @intCast(@min(@as(u64, n), proj.twopass_bytes / k64));
        const aligned = (max_fit / 128) * 128;
        if (aligned == 0) return false;
        n_chunk = aligned;
        if (fitq2_twopass.alignUp256(@as(u64, n_chunk) * k64) > proj.twopass_bytes) {
            if (n_chunk <= 128) return false;
            n_chunk -= 128;
        }
    }
    const w_i8_bytes = fitq2_twopass.alignUp256(@as(u64, n_chunk) * k64);
    const rem_bytes = proj.twopass_bytes - w_i8_bytes;
    const tiles_m = fitq2_twopass.divCeilU32(m, 64);
    const tiles_n = fitq2_twopass.divCeilU32(n_chunk, 128);
    const base_ctas = tiles_m * tiles_n;
    const n_k128 = k / 128;
    var split_k: u32 = 1;
    if (base_ctas > 0 and base_ctas < fitq2_twopass.TARGET_MIN_CTAS and n_k128 >= 4 and rem_bytes > 0) {
        const desired_sk = @min(fitq2_twopass.MAX_SPLIT_K, @min(n_k128 / 2, fitq2_twopass.divCeilU32(fitq2_twopass.TARGET_MIN_CTAS, base_ctas)));
        const bytes_per_sk = @as(u64, m) * @as(u64, n_chunk) * 4;
        if (bytes_per_sk > 0) {
            const fit_sk: u32 = @intCast(@min(@as(u64, fitq2_twopass.MAX_SPLIT_K), rem_bytes / bytes_per_sk));
            if (fit_sk >= 2 and desired_sk >= 2) {
                split_k = @min(desired_sk, fit_sk);
            }
        }
    }
    const fuse_unrot = want_unrot and proj.desc.rot_out == 128 and (n & 127) == 0 and (n & 3) == 0;
    const partial_off_bytes = w_i8_bytes;

    var r0: u32 = 0;
    while (r0 < n) : (r0 += n_chunk) {
        const ns: u32 = @min(n_chunk, n - r0);
        const total_u4: u64 = (@as(u64, ns) * k64) >> 4;
        const x_grid: u32 = @intCast(@max(@as(u64, 1), @min(@as(u64, 4096), (total_u4 + 255) / 256)));
        const xa = abi.Hix2Hy41DenseArgs{
            .w_va = proj.desc.qdata_va + @as(u64, r0) * k64,
            .out_va = proj.twopass_va,
            .n_out = ns,
            .k_in = k,
        };
        const x_barrier = if (r0 == 0 and !skip_quant) false else mm_barrier;
        try device.submitKernelEx(q, xor80_k, .{ x_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&xa), null, .{ .flush_doorbell = false, .barrier = x_barrier });

        const fuse_u = (split_k == 1 and fuse_unrot);
        const mm2 = abi.Hix2Fitq2I8GemmA8Args{
            .x_i8_va = scratch.activation.va,
            .x_sc_va = scratch.scales.va,
            .x_sum_va = scratch.sums.va,
            .w_i8_va = proj.twopass_va,
            .eff_scale_va = fitq2_twopass.effScaleVa(proj.desc.eff_scale_va, r0),
            .out_signs_va = if (fuse_u) fitq2_twopass.outSignsVa(proj.desc.out_signs_va, r0) else 0,
            .out_va = if (split_k > 1) proj.twopass_va + partial_off_bytes else fitq2_twopass.outVaOffset(out_va, r0, false),
            .M = m,
            .ns = ns,
            .K = k,
            .out_stride = if (split_k > 1) ns else n,
            .shift_c = 0.0,
            .unit = 1.0,
            .flags = if (fuse_u) abi.HIX2_FITQ2_I8_GEMM_FLAG_UNROT else 0,
            .split_k = split_k,
        };
        const p2_k = if (split_k > 1) kernels.i8_gemm_a8_bm64_bn128_splitk else kernels.i8_gemm_a8_bm64_bn128;
        try device.submitKernelEx(q, p2_k, .{ fitq2_twopass.gemmGridX(m), fitq2_twopass.gemmGridY(ns), split_k }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mm2), null, .{ .flush_doorbell = false, .barrier = true });

        if (split_k > 1) {
            if (fuse_unrot) {
                const ur_args = abi.Hix2FitqSplitKReduceUnrotArgs{
                    .partial_va = proj.twopass_va + partial_off_bytes,
                    .eff_scale_va = fitq2_twopass.effScaleVa(proj.desc.eff_scale_va, r0),
                    .out_signs_va = fitq2_twopass.outSignsVa(proj.desc.out_signs_va, r0),
                    .out_va = fitq2_twopass.outVaOffset(out_va, r0, false),
                    .m_tokens = m,
                    .r_total = ns,
                    .out_stride = n,
                    .split_k = split_k,
                    .rot_out = proj.desc.rot_out,
                    .out_f32 = 0,
                };
                try device.submitKernelEx(q, kernels.splitk_reduce_unrot, .{ (ns + 511) / 512, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ur_args), null, .{ .flush_doorbell = false, .barrier = true });
            } else {
                const red_args = abi.Hix2V5SplitKReduceArgs{
                    .partial_va = proj.twopass_va + partial_off_bytes,
                    .row_scale_va = fitq2_twopass.effScaleVa(proj.desc.eff_scale_va, r0),
                    .x_sc_va = 0,
                    .out_va = fitq2_twopass.outVaOffset(out_va, r0, false),
                    .m_tokens = m,
                    .r_total = ns,
                    .out_stride = n,
                    .split_k = split_k,
                    .out_f32 = 0,
                    .pad = 0,
                };
                try device.submitKernelEx(q, kernels.splitk_reduce, .{ (ns + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), null, .{ .flush_doorbell = false, .barrier = true });
            }
        }
    }
    if (want_unrot and !fuse_unrot) {
        try proj.submitUnrot(device, q, kernels, out_va, n, m, .{ .flush_doorbell = false, .barrier = true });
    }
    return true;
}

/// Runs a dense FITQ2 projection with Wave 2c-8 `V2_PLAIN8` fast paths (`plain8_m8` for m=2..8,
/// `xor80_u8_to_i8` + `i8_gemm_a8_bm64_bn128` fused unrot for m>=256).
pub fn submitProjFast(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    p8_k: Plain8FastKernels,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    out_va: u64,
    m: u32,
    skip_quant: bool,
    skip_unrot: bool,
    barrier: bool,
) !void {
    const k = proj.desc.k_cols;
    const n = proj.desc.r_total;
    const want_unrot = !skip_unrot and proj.desc.rot_out > 1;
    if (m > 0 and proj.desc.code == abi.HIX2_FITQ_CODE_V2_PLAIN8) {
        if (m >= 2 and m <= 8 and (n & 7) == 0 and (k & 255) == 0) {
            if (p8_k.plain8_m8) |pk| {
                if (!skip_quant) {
                    try submitQuantFast(device, q, kernels, p8_k.quant_a8_blk128_fast, scratch, x_va, proj.desc.sign_in_va, proj.desc.rot_in, k, k, m, .{ .flush_doorbell = false, .barrier = barrier });
                }
                const mm_barrier = if (skip_quant) barrier else true;
                const args = abi.Hix2FitqGemvA8Args{
                    .x_i8_va = scratch.activation.va,
                    .x_sc_va = scratch.scales.va,
                    .x_sum_va = scratch.sums.va,
                    .desc_va = proj.desc_va,
                    .router_ids_va = 0,
                    .out_va = out_va,
                    .m_tokens = m,
                    .out_stride = n,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 0,
                };
                try device.submitKernelEx(q, pk, .{ n / 8, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .flush_doorbell = false, .barrier = mm_barrier });
                if (want_unrot) {
                    try submitUnrotFast(device, q, kernels, p8_k.unrot_out_fast, proj, out_va, m, .{ .flush_doorbell = false, .barrier = true });
                }
                return;
            }
        } else if (m >= 256 and proj.twopass_va != 0 and proj.twopass_bytes > 0 and kernels.has_twopass and (n & 15) == 0 and (k & 15) == 0) {
            if (p8_k.xor80_u8_to_i8) |xk| {
                if (try submitProjPlain8TwoPass(device, q, kernels, xk, scratch, proj, x_va, out_va, m, skip_quant, want_unrot, barrier)) {
                    return;
                }
            }
        }
    }
    if (m >= 2 and m <= 8 and proj.byte_desc_va != 0 and (n & 31) == 0 and (k & 127) == 0 and
        (proj.desc.code == abi.HIX2_FITQ_CODE_FQ6 or proj.desc.code == abi.HIX2_FITQ_CODE_FQ5P5 or proj.desc.code == abi.HIX2_FITQ_CODE_FQ5 or proj.desc.code == abi.HIX2_FITQ_CODE_FQ4))
    {
        if (p8_k.verify_bytes_m8) |vb8| {
            if (!skip_quant) {
                try submitQuantFast(device, q, kernels, p8_k.quant_a8_blk128_fast, scratch, x_va, proj.desc.sign_in_va, proj.desc.rot_in, k, k, m, .{ .flush_doorbell = false, .barrier = barrier });
            }
            const mm_barrier = if (skip_quant) barrier else true;
            const bargs = abi.Hix2FitqGemvA8Args{
                .x_i8_va = scratch.activation.va,
                .x_sc_va = scratch.scales.va,
                .x_sum_va = scratch.sums.va,
                .desc_va = proj.byte_desc_va,
                .router_ids_va = 0,
                .out_va = out_va,
                .m_tokens = m,
                .out_stride = n,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = 0,
            };
            try device.submitKernelEx(q, vb8, .{ n / 32, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&bargs), null, .{ .flush_doorbell = false, .barrier = mm_barrier });
            if (want_unrot) {
                try submitUnrotFast(device, q, kernels, p8_k.unrot_out_fast, proj, out_va, m, .{ .flush_doorbell = false, .barrier = true });
            }
            return;
        }
    }
    var do_skip_quant = skip_quant;
    var mm_barrier = barrier;
    if (!skip_quant and m >= 1 and m <= 32 and (proj.desc.rot_in <= 1 or proj.desc.rot_in == 128) and k > 0 and (k & 127) == 0 and p8_k.quant_a8_blk128_fast != null) {
        try submitQuantFast(device, q, kernels, p8_k.quant_a8_blk128_fast, scratch, x_va, proj.desc.sign_in_va, proj.desc.rot_in, k, k, m, .{ .flush_doorbell = false, .barrier = barrier });
        do_skip_quant = true;
        mm_barrier = true;
    }
    const use_fast_unrot = want_unrot and p8_k.unrot_out_fast != null and m >= 1 and m <= 32 and proj.desc.rot_out <= 128 and n > 0 and (n & 127) == 0;
    try proj.submitWithOpts(
        device,
        q,
        kernels,
        scratch,
        x_va,
        k,
        out_va,
        n,
        m,
        .{ .flush_doorbell = false, .barrier = mm_barrier },
        .{ .skip_quant = do_skip_quant, .skip_unrot = skip_unrot or use_fast_unrot, .barrier = mm_barrier },
    );
    if (use_fast_unrot) {
        try submitUnrotFast(device, q, kernels, p8_k.unrot_out_fast, proj, out_va, m, .{ .flush_doorbell = false, .barrier = true });
    }
}

/// Runs a dense FITQ2 projection (`x[m, K] -> out[m, N]` in FP16), unrotating output if `rot_out > 1`.
pub fn submitProj(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    out_va: u64,
    m: u32,
) !void {
    try proj.submit(
        device,
        q,
        kernels,
        scratch,
        x_va,
        proj.desc.k_cols,
        out_va,
        proj.desc.r_total,
        m,
        .{ .flush_doorbell = false, .barrier = true },
    );
}

/// Runs a dense FITQ2 projection reusing the already-quantized input in `scratch` when
/// `sign_in_va`, `rot_in`, and `k_cols` match `prev_proj` (zero extra `quant_a8_blk128` launch).
pub fn submitProjReuseQuant(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    scratch: ProjScratch,
    proj: Projection,
    prev_proj: Projection,
    x_va: u64,
    out_va: u64,
    m: u32,
) !void {
    const can_skip = (proj.desc.k_cols == prev_proj.desc.k_cols and
        proj.desc.rot_in == prev_proj.desc.rot_in and
        proj.desc.sign_in_va == prev_proj.desc.sign_in_va);
    try proj.submitWithOpts(
        device,
        q,
        kernels,
        scratch,
        x_va,
        proj.desc.k_cols,
        out_va,
        proj.desc.r_total,
        m,
        .{ .flush_doorbell = false, .barrier = true },
        .{ .skip_quant = can_skip, .barrier = false },
    );
}

/// Runs FITQ2 `lm_head` (`x[m, K] -> logits_f32[m, N]` directly in FP32; expects `rot_out == 1`).
pub fn submitLmHeadF32(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_q: ?hal.KernelDesc,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    out_f32_va: u64,
    m: u32,
) !void {
    return submitLmHeadF32Strided(device, q, kernels, fast_q, scratch, proj, x_va, out_f32_va, m, proj.desc.r_total);
}

/// Strided variant for DFly2.1 writing TP-local vocab slice into `[m, full_vocab]` FP32 logits.
/// Uses multi-row `gemv_a8_m8` / `gemv_a8_m4` for `2 <= m <= 8` so the 120K `fq6` weight matrix
/// is read ONCE per step instead of `m` times.
pub fn submitLmHeadF32Strided(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_q: ?hal.KernelDesc,
    scratch: ProjScratch,
    proj: Projection,
    x_va: u64,
    out_f32_va: u64,
    m: u32,
    out_stride: u32,
) !void {
    if (m == 0) return;
    if (proj.desc.rot_out > 1) return error.UnsupportedLmHeadRotation;
    const opts = hal.DispatchOpts{ .flush_doorbell = false, .barrier = true };
    try submitQuantFast(device, q, kernels, fast_q, scratch, x_va, proj.desc.sign_in_va, proj.desc.rot_in, proj.desc.k_cols, proj.desc.k_cols, m, opts);
    const ck = kernels.forCode(proj.desc.code);
    const args = abi.Hix2FitqGemvA8Args{
        .x_i8_va = scratch.activation.va,
        .x_sc_va = scratch.scales.va,
        .x_sum_va = scratch.sums.va,
        .desc_va = proj.desc_va,
        .router_ids_va = 0,
        .out_va = out_f32_va,
        .m_tokens = m,
        .out_stride = out_stride,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = 1,
        .use_slc = 0,
    };
    if (m >= 2 and m <= 8 and ck.has_m4_m8) {
        const kern = if (m <= 4) ck.gemv_a8_m4 else ck.gemv_a8_m8;
        try device.submitKernelEx(
            q,
            kern,
            .{ (proj.desc.r_total + 63) / 64, 1, 1 },
            .{ 64, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
        return;
    }
    const use_sk4 = (proj.desc.k_cols >= 512 and ck.gemv_a8_cta_sk4.symbol_ptr != 0);
    try device.submitKernelEx(
        q,
        if (use_sk4) ck.gemv_a8_cta_sk4 else ck.gemv_a8,
        .{ (proj.desc.r_total + 63) / 64, m, 1 },
        .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
        0,
        std.mem.asBytes(&args),
        null,
        opts,
    );
}

fn submitMoeCodeDispatch(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ck: fitq.Fitq2CodeKernels,
    k_cols: u32,
    n_out: u32,
    m: u32,
    pairs: u32,
    tile_bm: u32,
    n_experts_local: u32,
    ms: MoeScratch,
    args: abi.Hix2FitqGemvA8Args,
    opts: hal.DispatchOpts,
) !void {
    if (m >= 2 and m <= 8 and pairs <= 128) {
        const gargs = abi.Hix2FitqGemvA8GroupedArgs{
            .x_i8_va = args.x_i8_va,
            .x_sc_va = args.x_sc_va,
            .x_sum_va = args.x_sum_va,
            .desc_va = args.desc_va,
            .groups_va = ms.groups.va,
            .num_uniq_va = ms.num_uniq.va,
            .out_va = args.out_va,
            .out_stride = args.out_stride,
            .out_f32 = args.out_f32,
            .use_slc = args.use_slc,
            .x_is_pid = @intFromBool(args.x_src_div == 1),
        };
        if (n_out % 32 == 0) {
            if (ck.compact_sk4) |compact| {
                const grid_y: u32 = if (m >= 5) 48 else 8;
                try device.submitKernelEx(q, compact, .{ n_out / 32, grid_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gargs), null, opts);
                return;
            }
        }
        const gkern = ck.selectGroupedKernel(true, true, m);
        try device.submitKernelEx(q, gkern, .{ (n_out + 63) / 64, @min(pairs, n_experts_local), 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gargs), null, opts);
        return;
    }
    if (m > 8 and tile_bm > 0) {
        const gemm = abi.Hix2FitqGemmA8Args{
            .x_i8_va = args.x_i8_va,
            .x_sc_va = args.x_sc_va,
            .x_sum_va = args.x_sum_va,
            .sorted_ids_va = ms.sorted_ids.va,
            .cta_info_va = ms.cta_info.va,
            .num_ctas_va = ms.num_ctas.va,
            .descs_va = args.desc_va,
            .out_va = args.out_va,
            .pairs = pairs,
            .x_src_div = args.x_src_div,
            .out_stride = args.out_stride,
            .expert_mod = n_experts_local,
            .out_f32 = args.out_f32,
            .split_k = 0,
        };
        const padding: u64 = @as(u64, tile_bm - 1) * @min(pairs, n_experts_local);
        const max_ctas: u32 = @intCast((@as(u64, pairs) + padding) / tile_bm);
        if (tile_bm == 64 and ck.has_bm64_bn128) {
            try device.submitKernelEx(q, ck.gemm_a8_bm64_bn128, .{ max_ctas, (n_out + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
        } else if (tile_bm == 64) {
            try device.submitKernelEx(q, ck.gemm_a8_bm64, .{ max_ctas, (n_out + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
        } else {
            try device.submitKernelEx(q, ck.gemm_a8_bm16, .{ max_ctas, (n_out + 127) / 128, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gemm), null, opts);
        }
        return;
    }
    const use_sk4 = (k_cols >= 512 and ck.gemv_a8_cta_sk4.symbol_ptr != 0);
    try device.submitKernelEx(
        q,
        if (use_sk4) ck.gemv_a8_cta_sk4 else ck.gemv_a8,
        .{ (n_out + 63) / 64, args.m_tokens, 1 },
        .{ if (use_sk4) @as(u32, 256) else 64, 1, 1 },
        0,
        std.mem.asBytes(&args),
        null,
        opts,
    );
}

fn submitRoutedMixed(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    codes: u32,
    k_cols: u32,
    n_out: u32,
    m: u32,
    pairs: u32,
    tile_bm: u32,
    n_experts_local: u32,
    ms: MoeScratch,
    args: abi.Hix2FitqGemvA8Args,
    opts: hal.DispatchOpts,
) !void {
    var pending = codes;
    var first = true;
    for ([_]struct { mask: u32, ck: fitq.Fitq2CodeKernels }{
        .{ .mask = fitq.FITQ2_V4_LO_CODE_MASK, .ck = kernels.v4_lo },
        .{ .mask = fitq.FITQ2_V4_HI_CODE_MASK, .ck = kernels.v4_hi },
    }) |group| {
        const matched = @popCount(pending & group.mask);
        const use_group = kernels.has_v4_split and (matched > 1 or (matched == 1 and m >= 2 and m <= 8 and group.ck.compact_sk4 != null));
        if (use_group) {
            var k_opts = opts;
            if (!first) k_opts.barrier = false;
            try submitMoeCodeDispatch(device, q, group.ck, k_cols, n_out, m, pairs, tile_bm, n_experts_local, ms, args, k_opts);
            first = false;
            pending &= ~group.mask;
        }
    }
    while (pending != 0) {
        const code = @ctz(pending);
        pending &= pending - 1;
        const ck = kernels.forCode(code);
        var k_opts = opts;
        if (!first) k_opts.barrier = false;
        try submitMoeCodeDispatch(device, q, ck, k_cols, n_out, m, pairs, tile_bm, n_experts_local, ms, args, k_opts);
        first = false;
    }
}

/// Exact lossless FITQ 2.0 LatentMoE dispatch under striped EP:
///   - m=1: single-token `gemv_a8_cta_sk4`
///   - m=2..8 (verify): striped-EP `group_small_m` + grouped `compact_sk4` / `gemv_a8_cta_sk4_grouped`
///   - m>8 (prefill): striped-EP `sort_hist` + `sort_scatter` + grouped `bm64_bn128` / `bm64` / `bm16`
/// Prep stage for FITQ 2.0 MoE: grouping/sorting + input quantization.
/// Returns `tile_bm` for the body dispatch. `first_barrier` controls whether
/// the very first kernel waits on prior queue work (allowing overlap with
/// a disjoint preceding kernel such as `swiglu_plain` for the shared expert).
pub fn submitMoeFitq2Prep(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    fast_q: ?hal.KernelDesc,
    sort_k: ?MoeSortKernels,
    ms: MoeScratch,
    layer: *const Hy41Fitq2Layer,
    x_lat_va: u64,
    topk_idx_va: u64,
    m: u32,
    top_k: u32,
    rdim: u32,
    packed_ep_mod: u32,
    first_barrier: bool,
) !u32 {
    const pairs: u32 = m * top_k;
    const first_opts = hal.DispatchOpts{ .flush_doorbell = false, .barrier = first_barrier };
    const opts = hal.DispatchOpts{ .flush_doorbell = false, .barrier = true };
    const n_exp_global: u32 = packed_ep_mod & 0xFFFF;
    const ep_world: u32 = (packed_ep_mod >> 16) & 0xFF;
    const ep_rank: u32 = (packed_ep_mod >> 24) & 0xFF;
    var tile_bm: u32 = 0;

    if (sort_k) |sk| {
        if (m >= 2 and m <= 8 and pairs <= 128) {
            const ga = abi.Hix2Qwen4MoeGroupSmallMArgs{
                .router_ids_va = topk_idx_va,
                .groups_va = ms.groups.va,
                .num_uniq_va = ms.num_uniq.va,
                .pairs = pairs,
                .top_k = top_k,
                .expert_mod = n_exp_global,
                .pad = (ep_rank << 16) | (ep_world << 8) | 0,
            };
            try device.submitKernelEx(q, sk.group_small_m, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ga), null, first_opts);
        } else if (m > 8) {
            tile_bm = if (m >= 512) 64 else 16;
            const g_sort: u32 = @max(@as(u32, 1), @min((pairs + 255) / 256, @as(u32, MOE_SORT_MAX_CTAS)));
            const spa = abi.Hix2Qwen4MoeSortParArgs{
                .router_ids_va = topk_idx_va,
                .sorted_ids_va = ms.sorted_ids.va,
                .cta_info_va = ms.cta_info.va,
                .num_ctas_va = ms.num_ctas.va,
                .cta_hist_va = ms.cta_hist.va,
                .m_tokens = m,
                .top_k = top_k,
                .expert_mod = n_exp_global,
                .tile_bm = tile_bm,
                .num_ctas_sort = g_sort,
                .pad = (ep_rank << 16) | (ep_world << 8),
            };
            try device.submitKernelEx(q, sk.sort_hist, .{ g_sort, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, first_opts);
            try device.submitKernelEx(q, sk.sort_scatter, .{ g_sort, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, opts);
        }
    }

    const quant = abi.Hix2FitqQuantA8Blk128Args{
        .x_va = x_lat_va,
        .sign_in_va = layer.gate_up_sign_in_va,
        .out_i8_va = ms.in_q.activation.va,
        .out_sc_va = ms.in_q.scales.va,
        .out_sum_va = ms.in_q.sums.va,
        .n_rows = m,
        .k_cols = rdim,
        .rot_in = layer.gate_up_rot_in,
        .x_stride = rdim,
        .blk_size = abi.HIX2_FITQ_A8_BLOCK_SIZE,
        ._pad = 0,
    };
    const quant_opts = hal.DispatchOpts{
        .flush_doorbell = false,
        .barrier = if (sort_k == null or m == 1) first_barrier else false,
    };
    if (fast_q) |fq| {
        if (m >= 1 and m <= 32 and (layer.gate_up_rot_in <= 1 or layer.gate_up_rot_in == 128) and rdim > 0 and (rdim & 127) == 0) {
            try device.submitKernelEx(q, fq, .{ rdim / 128, m, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&quant), null, quant_opts);
            return tile_bm;
        }
    }
    try device.submitKernelEx(q, kernels.quant_a8_blk128, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&quant), null, quant_opts);
    return tile_bm;
}

/// Body stage for FITQ 2.0 MoE, optionally overlapping `shared_down`'s
/// quant/matmul/unrot stages with the routed experts' `gate_up`/`clamped_swiglu`/`down`
/// kernels (caller MUST pass `shared_down` only when `m <= 8` so `twopass_va` is unused).
pub fn submitMoeFitq2BodyWithSharedDown(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    ms: MoeScratch,
    layer: *const Hy41Fitq2Layer,
    topk_idx_va: u64,
    topk_w_va: u64,
    out_lat_va: u64,
    m: u32,
    top_k: u32,
    rdim: u32,
    mid: u32,
    swiglu_limit: f32,
    packed_ep_mod: u32,
    tile_bm: u32,
    proj_scratch: ProjScratch,
    shared_down: ?Projection,
    sh_act_va: u64,
    sh_out_va: u64,
    p8_k: Plain8FastKernels,
) !void {
    const pairs: u32 = m * top_k;
    const opts = hal.DispatchOpts{ .flush_doorbell = false, .barrier = true };
    const n_exp_global: u32 = packed_ep_mod & 0xFFFF;
    const ep_world: u32 = (packed_ep_mod >> 16) & 0xFF;
    const n_exp_local: u32 = if (ep_world > 1) n_exp_global / ep_world else n_exp_global;

    try submitRoutedMixed(device, q, kernels, layer.gate_up_codes, rdim, 2 * mid, m, pairs, tile_bm, n_exp_local, ms, .{
        .x_i8_va = ms.in_q.activation.va,
        .x_sc_va = ms.in_q.scales.va,
        .x_sum_va = ms.in_q.sums.va,
        .desc_va = layer.gate_up_descs_va,
        .router_ids_va = topk_idx_va,
        .out_va = ms.gate_up.va,
        .m_tokens = pairs,
        .out_stride = 2 * mid,
        .expert_mod = packed_ep_mod,
        .x_src_div = top_k,
        .out_f32 = 0,
        .use_slc = 0,
    }, opts);
    if (shared_down) |sd| {
        try submitProjQuant(device, q, kernels, p8_k.quant_a8_blk128_fast, proj_scratch, sd, sh_act_va, m, false);
    }

    const sw_kern = kernels.clamped_swiglu_quant_a8_blk128 orelse return error.MissingClampedSwigluKernel;
    const swiglu = abi.Hix2FitqClampedSwigluQuantA8Args{
        .swiglu = .{
            .gate_up_va = ms.gate_up.va,
            .w13_descs_va = layer.gate_up_descs_va,
            .w2_descs_va = layer.down_descs_va,
            .sorted_ids_va = topk_idx_va,
            .out_i8_va = ms.mid_q.activation.va,
            .out_sc_va = ms.mid_q.scales.va,
            .out_sum_va = ms.mid_q.sums.va,
            .n_pairs = pairs,
            .k_cols = mid,
            .expert_mod = packed_ep_mod,
            .gate_up_stride = 2 * mid,
        },
        .limit = swiglu_limit,
        ._pad = 0,
    };
    if (p8_k.clamped_swiglu_quant_fast) |sf| {
        if (m <= 32 and mid > 0 and (mid & 127) == 0) {
            try device.submitKernelEx(q, sf, .{ mid / 128, pairs, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&swiglu), null, opts);
        } else {
            try device.submitKernelEx(q, sw_kern, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swiglu), null, opts);
        }
    } else {
        try device.submitKernelEx(q, sw_kern, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swiglu), null, opts);
    }
    if (shared_down) |sd| {
        try submitProjFast(device, q, kernels, p8_k, proj_scratch, sd, sh_act_va, sh_out_va, m, true, true, false);
    }

    try submitRoutedMixed(device, q, kernels, layer.down_codes, mid, rdim, m, pairs, tile_bm, n_exp_local, ms, .{
        .x_i8_va = ms.mid_q.activation.va,
        .x_sc_va = ms.mid_q.scales.va,
        .x_sum_va = ms.mid_q.sums.va,
        .desc_va = layer.down_descs_va,
        .router_ids_va = topk_idx_va,
        .out_va = ms.down_pairs.va,
        .m_tokens = pairs,
        .out_stride = rdim,
        .expert_mod = packed_ep_mod,
        .x_src_div = 1,
        .out_f32 = 0,
        .use_slc = 0,
    }, opts);
    if (shared_down) |sd| {
        try submitProjUnrot(device, q, kernels, p8_k.unrot_out_fast, sd, sh_out_va, m, false);
    }

    const red = abi.Hix2FitqMoeUnrotReduceArgs{
        .y_pairs_va = ms.down_pairs.va,
        .descs_va = layer.down_descs_va,
        .sorted_ids_va = 0,
        .eids_va = topk_idx_va,
        .weights_va = topk_w_va,
        .out_va = out_lat_va,
        .n_tokens = m,
        .top_k = top_k,
        .n_cols = rdim,
        .y_stride = rdim,
        .out_stride = rdim,
        .expert_mod = packed_ep_mod,
        .y_f32 = 0,
        .out_f32 = 0,
        .accum = 0,
        ._pad = 0,
    };
    if (p8_k.moe_unrot_reduce_fast) |rf| {
        if (m <= 32 and rdim > 0 and (rdim & 127) == 0) {
            try device.submitKernelEx(q, rf, .{ rdim / 128, m, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&red), null, opts);
            return;
        }
    }
    try device.submitKernelEx(q, kernels.moe_unrot_reduce, .{ (rdim + 511) / 512, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&red), null, opts);
}

pub fn submitMoeFitq2(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    kernels: *const fitq.Fitq2Kernels,
    p8_k: Plain8FastKernels,
    sort_k: ?MoeSortKernels,
    ms: MoeScratch,
    layer: *const Hy41Fitq2Layer,
    x_lat_va: u64,
    topk_idx_va: u64,
    topk_w_va: u64,
    out_lat_va: u64,
    m: u32,
    top_k: u32,
    rdim: u32,
    mid: u32,
    swiglu_limit: f32,
    packed_ep_mod: u32,
) !void {
    const tile_bm = try submitMoeFitq2Prep(device, q, kernels, p8_k.quant_a8_blk128_fast, sort_k, ms, layer, x_lat_va, topk_idx_va, m, top_k, rdim, packed_ep_mod, true);
    const dummy_scratch = ProjScratch{
        .activation = .{ .va = 0, .offset = 0, .size = 0 },
        .scales = .{ .va = 0, .offset = 0, .size = 0 },
        .sums = .{ .va = 0, .offset = 0, .size = 0 },
    };
    try submitMoeFitq2BodyWithSharedDown(device, q, kernels, ms, layer, topk_idx_va, topk_w_va, out_lat_va, m, top_k, rdim, mid, swiglu_limit, packed_ep_mod, tile_bm, dummy_scratch, null, 0, 0, p8_k);
}

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "packEpMod matches kir_resolve_local_eid bit layout" {
    const t = std.testing;
    for (0..4) |rank| {
        const packed_mod = packEpMod(512, 4, @intCast(rank));
        try t.expectEqual(@as(u32, 512), packed_mod & 0xFFFF);
        try t.expectEqual(@as(u32, 4), (packed_mod >> 16) & 0xFF);
        try t.expectEqual(@as(u32, @intCast(rank)), (packed_mod >> 24) & 0xFF);
        for (0..512) |eid| {
            const belongs = (eid % 4) == rank;
            const local_id = eid / 4;
            if (belongs) {
                try t.expectEqual(eid, local_id * 4 + rank);
            }
        }
    }
}

test "Hy4.1 FITQ2 TP=4 shard boundaries are all 128-aligned" {
    const t = std.testing;
    const cfg = hy_cfg.Hy41Config.initDefault();
    const plan = try hy_weights.TpEpShardPlan.init(&cfg, 4, 0, 4, 0);
    try t.expectEqual(@as(u32, 0), (plan.local_sparse_heads * cfg.qkHeadDim()) % 128);
    try t.expectEqual(@as(u32, 0), (plan.local_swa_heads * cfg.qkHeadDim()) % 128);
    try t.expectEqual(@as(u32, 0), (plan.local_sparse_heads * cfg.v_head_dim) % 128);
    try t.expectEqual(@as(u32, 0), (plan.local_swa_heads * cfg.v_head_dim) % 128);
    try t.expectEqual(@as(u32, 0), plan.local_dense_inter % 128);
    try t.expectEqual(@as(u32, 0), plan.local_shared_inter % 128);
    try t.expectEqual(@as(u32, 0), plan.local_vocab_count % 128);
    try t.expectEqual(@as(u32, 128), plan.local_expert_count);
}

test "f32ToBf16Rne rounds correctly" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0x3F80), f32ToBf16Rne(1.0));
    try t.expectEqual(@as(u16, 0x4000), f32ToBf16Rne(2.0));
    try t.expectEqual(@as(u16, 0x0000), f32ToBf16Rne(0.0));
}

test "Hy41Config parses FITQ2 config.json without quantization_config" {
    const sample =
        \\{
        \\  "model_type": "hy_v4_flash",
        \\  "text_config": {
        \\    "hidden_size": 3072,
        \\    "vocab_size": 120832,
        \\    "num_hidden_layers": 42,
        \\    "swiglu_limit": 10.0,
        \\    "engram_layer_ids": [2, 12, 22, 32],
        \\    "engram_n_embed_per_ngram": 768,
        \\    "engram_n_head_per_ngram": 8,
        \\    "engram_max_ngram_size": 3,
        \\    "engram_pad_id": 120002
        \\  }
        \\}
    ;
    const cfg = try hy_cfg.parseConfigJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(u32, 42), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 4), cfg.num_engram_layers);
    try std.testing.expectEqual(@as(u32, 1), cfg.engram_layers[0].backbone_layer_idx);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), cfg.swiglu_limit, 1e-6);
}
