const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const decode = @import("decode.zig");
const prefill = @import("prefill.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");

const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const EXPERT_MOD: usize = decode.EXPERT_MOD;
const SOFTCAP: f32 = decode.SOFTCAP;

const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
const q_sync = hal.DispatchOpts{ .barrier = true, .flush_doorbell = true };

comptime {
    if (@sizeOf(abi.Hix2BatchedDenseSeg) != 48) @compileError("Hix2BatchedDenseSeg size mismatch");
    if (@sizeOf(abi.Hix2BatchedDenseMultiArgs) != 400) @compileError("Hix2BatchedDenseMultiArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedKvPrepArgs) != 136) @compileError("Hix2BatchedKvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedAttnSplitArgs) != 160) @compileError("Hix2BatchedAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2DecodeL3MqSplitArgs) != 176) @compileError("Hix2DecodeL3MqSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedAttnReduceArgs) != 80) @compileError("Hix2BatchedAttnReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedSconvResArgs) != 88) @compileError("Hix2BatchedSconvResArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedMoeGroupArgs) != 56) @compileError("Hix2BatchedMoeGroupArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedMoeFwhtArgs) != 72) @compileError("Hix2BatchedMoeFwhtArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedHi2MoeArgs) != 72) @compileError("Hix2BatchedHi2MoeArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedMoeAccumSconvResArgs) != 80) @compileError("Hix2BatchedMoeAccumSconvResArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedSoftcapArgmaxArgs) != 32) @compileError("Hix2BatchedSoftcapArgmaxArgs size mismatch");
    if (@sizeOf(abi.Hix2CopyF32Args) != 24) @compileError("Hix2CopyF32Args size mismatch");
    if (@sizeOf(abi.Hix2MoeWeightedSumF32Args) != 40) @compileError("Hix2MoeWeightedSumF32Args size mismatch");
    if (@sizeOf(abi.Hix2SoftcapArgmaxValArgs) != 32) @compileError("Hix2SoftcapArgmaxValArgs size mismatch");
}

const CopyF32Args = abi.Hix2CopyF32Args;
const MoeWeightedSumF32Args = abi.Hix2MoeWeightedSumF32Args;
const SoftcapArgmaxValArgs = abi.Hix2SoftcapArgmaxValArgs;

pub const BatchedDecodeKernels = struct {
    dense_multi: hal.KernelDesc,
    kv_prep_paged: hal.KernelDesc,
    rel_attn_split: hal.KernelDesc,
    rel_attn_reduce: hal.KernelDesc,
    decode_l3_mq4_fp16: hal.KernelDesc,
    decode_l3_mq4_i8: hal.KernelDesc,
    decode_l3_mq8_fp16: hal.KernelDesc,
    decode_l3_mq8_i8: hal.KernelDesc,
    sconv_res: hal.KernelDesc,
    moe_group: hal.KernelDesc,
    moe_fwht_scale: hal.KernelDesc,
    hi2_moe: hal.KernelDesc,
    moe_accum_sconv_res: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    embed_norm: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_prep: hal.KernelDesc,
    msg_gate_mix_norm: hal.KernelDesc,
    final_norm_tap: hal.KernelDesc,
    copy_f32: hal.KernelDesc,
    moe_router_topk8_prefill: hal.KernelDesc,
    decode_megakernel: hal.KernelDesc,
    sample_logits: ?hal.KernelDesc = null,
    sconv_res_attn_f32: ?hal.KernelDesc = null,
    sconv_res_f32: ?hal.KernelDesc = null,
    moe_weighted_sum_f32: ?hal.KernelDesc = null,
    softcap_argmax_val: ?hal.KernelDesc = null,
    softcap_argmax_part: ?hal.KernelDesc = null,
    softcap_argmax_final: ?hal.KernelDesc = null,
};

pub fn loadBatchedDecodeKernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    p3_k: prefill.Phase3Kernels,
) !BatchedDecodeKernels {
    const bat_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_batched_decode.hsaco");

    return .{
        .dense_multi = p3_k.batched_dense_multi.?,
        .kv_prep_paged = try device.getKernel(bat_mod, "hix2_batched_kv_prep_paged"),
        .rel_attn_split = try device.getKernel(bat_mod, "hix2_batched_rel_attn_split"),
        .rel_attn_reduce = try device.getKernel(bat_mod, "hix2_batched_rel_attn_reduce"),
        .decode_l3_mq4_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_fp16"),
        .decode_l3_mq4_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_i8"),
        .decode_l3_mq8_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_fp16"),
        .decode_l3_mq8_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_i8"),
        .sconv_res = try device.getKernel(bat_mod, "hix2_batched_sconv_res"),
        .moe_group = try device.getKernel(bat_mod, "hix2_batched_moe_group"),
        .moe_fwht_scale = try device.getKernel(bat_mod, "hix2_batched_moe_fwht_scale"),
        .hi2_moe = try device.getKernel(bat_mod, "hix2_batched_hi2_moe"),
        .moe_accum_sconv_res = try device.getKernel(bat_mod, "hix2_batched_moe_accum_sconv_res"),
        .softcap_argmax = p3_k.batched_softcap_argmax.?,
        .embed_norm = p3_k.embed_norm,
        .attn_res = p3_k.attn_res,
        .msg_gate_prep = p3_k.msg_gate_prep,
        .msg_gate_mix_norm = p3_k.msg_gate_mix_norm,
        .final_norm_tap = p3_k.final_norm_tap,
        .copy_f32 = p3_k.copy_f32,
        .moe_router_topk8_prefill = p3_k.moe_router_topk8_prefill,
        .decode_megakernel = p3_k.decode_megakernel,
        .sample_logits = p3_k.sample_logits,
        .sconv_res_attn_f32 = try device.getKernel(bat_mod, "hix2_batched_sconv_res_attn_f32"),
        .sconv_res_f32 = try device.getKernel(bat_mod, "hix2_batched_sconv_res_f32"),
        .moe_weighted_sum_f32 = p3_k.moe_weighted_sum_f32,
        .softcap_argmax_val = p3_k.softcap_argmax_val,
        .softcap_argmax_part = p3_k.softcap_argmax_part,
        .softcap_argmax_final = p3_k.softcap_argmax_final,
    };
}

pub const GRAPH_CACHE_CAP: usize = 16;

pub const BatchedGraphKey = struct {
    batch_size: u32,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    o_out_f32: bool,
    tp_world: u32,
    need_full_logits: bool,
    shared_prefix_tokens: u32,
    full_max_splits: u32,
    full_split_kv: u32,
    win_max_splits: u32,
    stochastic_mask: u32,
    sampling_sig: u64,
};

pub const BatchedGraphEntry = struct {
    key: BatchedGraphKey,
    last_used: u64,
    graph: hal.AqlGraph,
};

pub const BatchedGraphCache = struct {
    entries: [GRAPH_CACHE_CAP]?BatchedGraphEntry = @splat(null),
    lru_clock: u64 = 0,

    pub fn deinit(self: *BatchedGraphCache) void {
        for (&self.entries) |*slot| {
            if (slot.*) |*e| {
                e.graph.deinit();
                slot.* = null;
            }
        }
    }

    pub fn invalidate(self: *BatchedGraphCache, target: *const BatchedGraphEntry) void {
        for (&self.entries) |*slot| {
            if (slot.*) |*e| {
                if (@intFromPtr(e) == @intFromPtr(target)) {
                    e.graph.deinit();
                    slot.* = null;
                    return;
                }
            }
        }
    }

    pub fn acquire(
        self: *BatchedGraphCache,
        device: hal.DeviceHAL,
        dev_idx: u32,
        key: BatchedGraphKey,
        is_hit: *bool,
    ) !*BatchedGraphEntry {
        self.lru_clock += 1;
        var empty_slot: ?usize = null;
        var oldest_slot: usize = 0;
        var oldest_tick: u64 = std.math.maxInt(u64);

        for (&self.entries, 0..) |*slot, i| {
            if (slot.*) |*e| {
                if (std.meta.eql(e.key, key)) {
                    e.last_used = self.lru_clock;
                    is_hit.* = true;
                    return e;
                }
                if (e.last_used < oldest_tick) {
                    oldest_tick = e.last_used;
                    oldest_slot = i;
                }
            } else if (empty_slot == null) {
                empty_slot = i;
            }
        }

        const dst_idx = empty_slot orelse oldest_slot;
        if (self.entries[dst_idx]) |*old| {
            old.graph.deinit();
            self.entries[dst_idx] = null;
        }
        const g = try hal.AqlGraph.init(std.heap.c_allocator, device, dev_idx, 1024 * 1024);
        self.entries[dst_idx] = .{
            .key = key,
            .last_used = self.lru_clock,
            .graph = g,
        };
        is_hit.* = false;
        return &self.entries[dst_idx].?;
    }
};

fn computeBatchMaxSplits(seq_pos: []const u32, shared_prefix_tokens: u32) struct { full: u32, full_split_kv: u32, win: u32 } {
    var full_max: u32 = 1;
    var full_split_kv: u32 = 0;
    var win_max: u32 = 1;
    const use_l3_mq = (shared_prefix_tokens >= 256) and (seq_pos.len >= 2) and (seq_pos.len <= 8);
    if (use_l3_mq) {
        var max_pos_b: u32 = 0;
        for (seq_pos) |sp| {
            if (sp > max_pos_b) max_pos_b = sp;
        }
        const split_kv = decode.computeSplitKv(max_pos_b, 0);
        full_split_kv = split_kv;
        full_max = max_pos_b / split_kv + 1;
    } else {
        for (seq_pos) |sp| {
            const sk = decode.computeSplitKv(sp, 0);
            const ns = sp / sk + 1;
            if (ns > full_max) full_max = ns;
        }
    }
    const win = cfg.sliding_window_size;
    for (seq_pos) |sp| {
        const lo_tok: u32 = if (win > 0 and sp >= win) (sp - win + 1) else 0;
        const sk = decode.computeSplitKv(sp, win);
        const base_lo = (lo_tok / sk) * sk;
        const ns = if (sp >= base_lo) ((sp - base_lo) / sk + 1) else 1;
        if (ns > win_max) win_max = ns;
    }
    return .{ .full = full_max, .full_split_kv = full_split_kv, .win = win_max };
}

fn computeStochasticMask(sampling_per_slot: ?[]const prefill.SamplingParams, n: usize) u32 {
    const sps = sampling_per_slot orelse return 0;
    var mask: u32 = 0;
    for (sps[0..n], 0..) |sp, bi| {
        if (sp.temperature > 0.0 and bi < 32) {
            mask |= (@as(u32, 1) << @intCast(bi));
        }
    }
    return mask;
}

fn computeSamplingSig(sampling_per_slot: ?[]const prefill.SamplingParams, n: usize) u64 {
    const sps = sampling_per_slot orelse return 0;
    var sig: u64 = 0;
    for (sps[0..n], 0..) |sp, bi| {
        if (sp.temperature > 0.0) {
            const mix = (@as(u64, @as(u32, @bitCast(sp.temperature))) << 32) ^
                (@as(u64, @as(u32, @bitCast(sp.top_p))) << 16) ^
                @as(u64, sp.top_k);
            sig = sig *% 0x9e3779b97f4a7c15 +% (mix ^ @as(u64, bi));
        }
    }
    return sig;
}

pub const BatchedDecodeWorkspace = struct {
    arena: ArenaMod.VramArena,
    max_batch: usize,
    max_splits: u32,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
    enable_graphs: bool = true,
    graph_hits: u64 = 0,
    graph_captures: u64 = 0,
    graph_cache: BatchedGraphCache = .{},
    meta_s: ArenaMod.VramSlice,
    meta_stride_u32: usize,
    tokens_s: ArenaMod.VramSlice,
    seq_pos_s: ArenaMod.VramSlice,
    seq_ids_s: ArenaMod.VramSlice,
    out_tok_s: ArenaMod.VramSlice,
    hidden_s: ArenaMod.VramSlice,
    pre_hidden_s: ArenaMod.VramSlice,
    prev_hidden_s: ArenaMod.VramSlice,
    residual_s: ArenaMod.VramSlice,
    block_states_s: ArenaMod.VramSlice,
    prev_blocks_s: ArenaMod.VramSlice,
    messages_s: ArenaMod.VramSlice,
    ar_qkv_s: ArenaMod.VramSlice,
    cat_s: ArenaMod.VramSlice,
    msg_glow_s: ArenaMod.VramSlice,
    hq_s: ArenaMod.VramSlice,
    q_raw_s: ArenaMod.VramSlice,
    k_raw_s: ArenaMod.VramSlice,
    v_raw_s: ArenaMod.VramSlice,
    gate_raw_s: ArenaMod.VramSlice,
    rel_raw_s: ArenaMod.VramSlice,
    sinks_s: ArenaMod.VramSlice,
    dyn_k_s: ArenaMod.VramSlice,
    dyn_v_s: ArenaMod.VramSlice,
    split_m_s: ArenaMod.VramSlice,
    split_l_s: ArenaMod.VramSlice,
    split_o_s: ArenaMod.VramSlice,
    attn_out_s: ArenaMod.VramSlice,
    o_out_s: ArenaMod.VramSlice,
    ln2_s: ArenaMod.VramSlice,
    router_ids_s: ArenaMod.VramSlice,
    router_wts_s: ArenaMod.VramSlice,
    pred_rids_s: ArenaMod.VramSlice,
    pred_rwts_s: ArenaMod.VramSlice,
    active_experts_s: ArenaMod.VramSlice,
    expert_offsets_s: ArenaMod.VramSlice,
    expert_pairs_s: ArenaMod.VramSlice,
    num_active_s: ArenaMod.VramSlice,
    x_rot_s: ArenaMod.VramSlice,
    gu_s: ArenaMod.VramSlice,
    expert_outs_s: ArenaMod.VramSlice,
    moe_sum_s: ArenaMod.VramSlice,
    argmax_val_s: ArenaMod.VramSlice,
    argmax_idx_s: ArenaMod.VramSlice,
    argmax_part_val_s: ArenaMod.VramSlice,
    argmax_part_idx_s: ArenaMod.VramSlice,
    logits_s: ArenaMod.VramSlice,
    tp_logits_stage: ?hal.GpuBuf = null,
    host_full_logits: ?[]f32 = null,
    host_logits_alloc: ?std.mem.Allocator = null,

    pub fn init(device: hal.DeviceHAL, kind: hal.MemKind, m: *const decode.MegaModel) !BatchedDecodeWorkspace {
        return initWithMaxBatch(device, kind, m, abi.HIX2_MAX_BATCH_DECODE);
    }

    pub fn initWithMaxBatch(device: hal.DeviceHAL, kind: hal.MemKind, m: *const decode.MegaModel, max_batch_in: usize) !BatchedDecodeWorkspace {
        const B: usize = @max(max_batch_in, 1);
        const lm_B: usize = B + 1;
        const max_splits: usize = 256;
        const H = cfg.hidden_size;
        const nh: usize = m.num_heads;
        const nkv: usize = m.num_kv_heads;
        const D = cfg.head_dim;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const inter: usize = m.inter_local;
        const top_k = cfg.num_experts_per_tok;
        const max_pairs = B * top_k;
        const emod: usize = m.expert_mod;
        const v_size: usize = m.vocab_local;
        const nh_sink_pad: usize = (nh + 3) & ~@as(usize, 3);
        const max_rot_cols: usize = @max(H, @as(usize, m.tp_k_pad));
        const meta_stride_bytes: usize = std.mem.alignForward(usize, B * @sizeOf(u32), 64);
        const meta_stride_u32: usize = meta_stride_bytes / @sizeOf(u32);

        const exact_bytes: usize =
            3 * meta_stride_bytes +
            lm_B * @sizeOf(u32) * 2 +
            B * H * @sizeOf(f32) * 4 +
            16 * B * H * @sizeOf(f32) * 2 +
            4 * B * H * @sizeOf(f32) +
            3 * B * H * @sizeOf(f32) +
            3 * B * 2 * H * @sizeOf(u16) +
            3 * B * cfg.loop_gate_rank * @sizeOf(f32) +
            3 * lm_B * H * @sizeOf(u16) +
            B * (2 * q_ch + 2 * kv_ch + nh * cfg.d_rel + 2 * H) * @sizeOf(u16) +
            B * (nh_sink_pad + 2 * nkv * 4) * @sizeOf(f32) +
            B * nh * max_splits * (2 + D) * @sizeOf(f32) +
            max_pairs * (@sizeOf(u32) * 2 + @sizeOf(f32) + max_rot_cols * 2 + 2 * inter * 2 + H * 2) +
            B * H * @sizeOf(f32) +
            lm_B * (@sizeOf(f32) + @sizeOf(u32)) +
            lm_B * 64 * (@sizeOf(f32) + @sizeOf(u32)) +
            (emod * 2 + 16) * @sizeOf(u32) +
            lm_B * v_size * @sizeOf(f32) +
            4 * 1024 * 1024;
        var arena = try ArenaMod.VramArena.init(device, m.dev_idx, exact_bytes, kind);
        errdefer arena.deinit(device);

        var mt_w13: u32 = m.max_tiles_dec_w1;
        var mt_w2: u32 = m.max_tiles_dec_w2;
        if (m.has_host_weights) {
            for (0..emod) |e| {
                const dw13 = m.packed_experts[e].desc_w13;
                const tw13 = (dw13.c3 + 63) / 64 + (dw13.c4 + 63) / 64 + (dw13.c2 + 63) / 64;
                if (tw13 > mt_w13) mt_w13 = tw13;
                const dw2 = m.packed_experts[e].desc_w2;
                const tw2 = (dw2.c3 + 63) / 64 + (dw2.c4 + 63) / 64 + (dw2.c2 + 63) / 64;
                if (tw2 > mt_w2) mt_w2 = tw2;
            }
        }

        const meta_s = try arena.alloc(3 * meta_stride_bytes, 64);

        return .{
            .arena = arena,
            .max_batch = B,
            .max_splits = @intCast(max_splits),
            .max_tiles_w13 = mt_w13,
            .max_tiles_w2 = mt_w2,
            .meta_s = meta_s,
            .meta_stride_u32 = meta_stride_u32,
            .tokens_s = .{ .va = meta_s.va, .offset = meta_s.offset, .size = B * @sizeOf(u32) },
            .seq_pos_s = .{ .va = meta_s.va + meta_stride_bytes, .offset = meta_s.offset + meta_stride_bytes, .size = B * @sizeOf(u32) },
            .seq_ids_s = .{ .va = meta_s.va + 2 * meta_stride_bytes, .offset = meta_s.offset + 2 * meta_stride_bytes, .size = B * @sizeOf(u32) },
            .out_tok_s = try arena.alloc(lm_B * @sizeOf(u32), 64),
            .hidden_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .pre_hidden_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .prev_hidden_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .residual_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .block_states_s = try arena.alloc(16 * B * H * @sizeOf(f32), 64),
            .prev_blocks_s = try arena.alloc(16 * B * H * @sizeOf(f32), 64),
            .messages_s = try arena.alloc(4 * B * H * @sizeOf(f32), 64),
            .ar_qkv_s = try arena.alloc(3 * B * H * @sizeOf(f32), 64),
            .cat_s = try arena.alloc(3 * B * 2 * H * @sizeOf(u16), 64),
            .msg_glow_s = try arena.alloc(3 * B * cfg.loop_gate_rank * @sizeOf(f32), 64),
            .hq_s = try arena.alloc(3 * lm_B * H * @sizeOf(u16), 64),
            .q_raw_s = try arena.alloc(B * q_ch * @sizeOf(u16), 64),
            .k_raw_s = try arena.alloc(B * kv_ch * @sizeOf(u16), 64),
            .v_raw_s = try arena.alloc(B * kv_ch * @sizeOf(u16), 64),
            .gate_raw_s = try arena.alloc(B * q_ch * @sizeOf(u16), 64),
            .rel_raw_s = try arena.alloc(B * nh * cfg.d_rel * @sizeOf(u16), 64),
            .sinks_s = try arena.alloc(B * nh_sink_pad * @sizeOf(f32), 64),
            .dyn_k_s = try arena.alloc(B * nkv * 4 * @sizeOf(f32), 64),
            .dyn_v_s = try arena.alloc(B * nkv * 4 * @sizeOf(f32), 64),
            .split_m_s = try arena.alloc(B * nh * max_splits * @sizeOf(f32), 64),
            .split_l_s = try arena.alloc(B * nh * max_splits * @sizeOf(f32), 64),
            .split_o_s = try arena.alloc(B * nh * max_splits * D * @sizeOf(f32), 64),
            .attn_out_s = try arena.alloc(B * q_ch * @sizeOf(u16), 64),
            .o_out_s = try arena.alloc(B * H * @sizeOf(u16), 64),
            .ln2_s = try arena.alloc(B * H * @sizeOf(u16), 64),
            .router_ids_s = try arena.alloc(max_pairs * @sizeOf(u32), 64),
            .router_wts_s = try arena.alloc(max_pairs * @sizeOf(f32), 64),
            .pred_rids_s = try arena.alloc(top_k * @sizeOf(u32), 64),
            .pred_rwts_s = try arena.alloc(top_k * @sizeOf(f32), 64),
            .active_experts_s = try arena.alloc((emod + 1) * @sizeOf(u32), 64),
            .expert_offsets_s = try arena.alloc((emod + 2) * @sizeOf(u32), 64),
            .expert_pairs_s = try arena.alloc(max_pairs * @sizeOf(u32), 64),
            .num_active_s = try arena.alloc(@sizeOf(u32), 64),
            .x_rot_s = try arena.alloc(max_pairs * max_rot_cols * @sizeOf(u16), 64),
            .gu_s = try arena.alloc(max_pairs * 2 * inter * @sizeOf(u16), 64),
            .expert_outs_s = try arena.alloc(max_pairs * H * @sizeOf(u16), 64),
            .moe_sum_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .argmax_val_s = try arena.alloc(lm_B * @sizeOf(f32), 64),
            .argmax_idx_s = try arena.alloc(lm_B * @sizeOf(u32), 64),
            .argmax_part_val_s = try arena.alloc(lm_B * 64 * @sizeOf(f32), 64),
            .argmax_part_idx_s = try arena.alloc(lm_B * 64 * @sizeOf(u32), 64),
            .logits_s = try arena.alloc(lm_B * v_size * @sizeOf(f32), 64),
        };
    }

    pub fn deinit(self: *BatchedDecodeWorkspace, device: hal.DeviceHAL) void {
        if (self.host_full_logits) |buf| {
            if (self.host_logits_alloc) |a| a.free(buf);
            self.host_full_logits = null;
        }
        if (self.tp_logits_stage) |buf| {
            device.freeMem(buf);
            self.tp_logits_stage = null;
        }
        self.graph_cache.deinit();
        self.arena.deinit(device);
    }

    pub fn asRaggedScratch(self: *const BatchedDecodeWorkspace) prefill.RaggedDecodeScratch {
        return .{
            .buf = self.arena.buf,
            .max_batch = self.max_batch,
            .max_splits = self.max_splits,
            .max_tiles_w13 = self.max_tiles_w13,
            .max_tiles_w2 = self.max_tiles_w2,
            .seq_pos_va = self.seq_pos_s.va,
            .seq_pos_off = self.seq_pos_s.offset,
            .seq_ids_va = self.seq_ids_s.va,
            .seq_ids_off = self.seq_ids_s.offset,
            .split_m_va = self.split_m_s.va,
            .split_l_va = self.split_l_s.va,
            .split_o_va = self.split_o_s.va,
            .active_experts_va = self.active_experts_s.va,
            .expert_offsets_va = self.expert_offsets_s.va,
            .expert_pairs_va = self.expert_pairs_s.va,
            .num_active_va = self.num_active_s.va,
            .x_rot_va = self.x_rot_s.va,
            .gu_va = self.gu_s.va,
            .hq_va = self.hq_s.va,
            .logits_va = self.logits_s.va,
            .logits_off = self.logits_s.offset,
            .argmax_val_va = self.argmax_val_s.va,
            .argmax_idx_va = self.argmax_idx_s.va,
            .argmax_part_val_va = self.argmax_part_val_s.va,
            .argmax_part_idx_va = self.argmax_part_idx_s.va,
            .out_tok_va = self.out_tok_s.va,
            .out_tok_off = self.out_tok_s.offset,
        };
    }
};

pub fn asRaggedKernels(k: BatchedDecodeKernels) !prefill.RaggedDecodeKernels {
    return .{
        .kv_prep_paged = k.kv_prep_paged,
        .rel_attn_split = k.rel_attn_split,
        .rel_attn_reduce = k.rel_attn_reduce,
        .sconv_res = k.sconv_res,
        .sconv_res_f32 = k.sconv_res_f32 orelse return error.KernelNotLoaded,
        .moe_group = k.moe_group,
        .moe_fwht_scale = k.moe_fwht_scale,
        .hi2_moe = k.hi2_moe,
    };
}

fn submitBatchedDenseMulti(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    m_batch: u32,
    k_cols: u32,
    use_slc: u32,
    segs_in: []const abi.Hix2BatchedDenseSeg,
    sig: ?*hal.Signal,
) !void {
    const opts = if (sig != null) q_sync else q_pipe;
    return submitBatchedDenseMultiEx(device, q, k, m_batch, k_cols, use_slc, segs_in, sig, opts);
}

fn submitBatchedDenseMultiEx(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    m_batch: u32,
    k_cols: u32,
    use_slc: u32,
    segs_in: []const abi.Hix2BatchedDenseSeg,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
) !void {
    if (segs_in.len == 0 or segs_in.len > abi.HIX2_BATCHED_DENSE_MAX_SEGS) return error.InvalidArgs;
    var args: abi.Hix2BatchedDenseMultiArgs = std.mem.zeroes(abi.Hix2BatchedDenseMultiArgs);
    args.num_segs = @intCast(segs_in.len);
    args.m_batch = m_batch;
    args.k_cols = k_cols;
    args.use_slc = use_slc;
    var total_tiles: u32 = 0;
    for (segs_in, 0..) |sg, i| {
        args.segs[i] = sg;
        total_tiles += (sg.n_rows + 3) / 4;
    }
    if (total_tiles == 0) return;
    const batch_tiles = (m_batch + abi.HIX2_MAX_BATCH_DECODE - 1) / abi.HIX2_MAX_BATCH_DECODE;
    try device.submitKernelEx(q, k.dense_multi, .{ total_tiles, batch_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), sig, opts);
}

pub fn runBatchedDecodeStep(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    return runBatchedDecodeStepWithPrefix(m, ws, q, sig, k, kv_mode, dense_mode, tokens, seq_pos, seq_ids, 0, out_tokens, out_logits);
}

pub fn runBatchedDecodeStepWithPrefix(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    return runBatchedDecodeStepWithSampling(m, ws, q, sig, k, kv_mode, dense_mode, tokens, seq_pos, seq_ids, shared_prefix_tokens, null, out_tokens, out_logits);
}

fn submitVisitPreD1(
    m: *const decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    o_out_f32: bool,
    B: u32,
    seq_pos: []const u32,
    shared_prefix_tokens: u32,
    v: usize,
    n_blocks: *u32,
    n_pre: *u32,
    n_prev: *u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const nh: u32 = m.num_heads;
    const nkv: u32 = m.num_kv_heads;
    const D: u32 = cfg.head_dim;
    const q_ch: u32 = nh * D;
    const kv_ch: u32 = nkv * D;
    const bs_stride: u32 = @intCast(ws.max_batch * H);
    const w8 = (dense_mode == abi.HIX2_DENSE_MODE_W8A16);

    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = &m.visit_descs[v];
    const max_l_blocks: u32 = @intCast(m.pager.maxLogicalBlocksForVisit(v));

    if (v == cfg.loop_start) {
        n_pre.* = n_blocks.*;
        const cp = CopyF32Args{ .src_va = ws.hidden_s.va, .dst_va = ws.pre_hidden_s.va, .count = B * H, .pad = 0 };
        try m.device.submitKernelEx(q, k.copy_f32, .{ (cp.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp), null, q_pipe);
    }
    if (ve.has_msgs and ve.layer_idx == cfg.loop_start) {
        n_prev.* = if (n_blocks.* > n_pre.* + 1) (n_blocks.* - n_pre.* - 1) else 0;
        const cp_prev = CopyF32Args{ .src_va = ws.hidden_s.va, .dst_va = ws.prev_hidden_s.va, .count = B * H, .pad = 0 };
        try m.device.submitKernelEx(q, k.copy_f32, .{ (cp_prev.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_prev), null, q_pipe);

        for (0..n_prev.*) |b_i| {
            const b_off = @as(u64, n_pre.* + 1 + @as(u32, @intCast(b_i))) * bs_stride * @sizeOf(f32);
            const d_off = @as(u64, b_i) * bs_stride * @sizeOf(f32);
            const cp_b = CopyF32Args{ .src_va = ws.block_states_s.va + b_off, .dst_va = ws.prev_blocks_s.va + d_off, .count = B * H, .pad = 0 };
            try m.device.submitKernelEx(q, k.copy_f32, .{ (cp_b.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_b), null, q_par);
        }

        const cp_hid = CopyF32Args{ .src_va = ws.pre_hidden_s.va, .dst_va = ws.hidden_s.va, .count = B * H, .pad = 0 };
        try m.device.submitKernelEx(q, k.copy_f32, .{ (cp_hid.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_hid), null, q_pipe);
        n_blocks.* = n_pre.*;
    }

    if (ve.has_msgs) {
        const mar = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.prev_blocks_s.va,
            .partial_va = ws.prev_hidden_s.va,
            .query_va = vis.msg_query_va,
            .norm_w_va = 0,
            .out_f32_va = ws.messages_s.va,
            .out_f16_va = 0,
            .m_tokens = B,
            .n_blocks = n_prev.*,
            .num_queries = 4,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar), null, q_pipe);
    }

    // Stage A
    if (ve.layer_idx == 0) {
        const l0n = abi.Hix2PrefillFinalNormArgs{
            .in_f32_va = ws.hidden_s.va,
            .norm_w_va = lay.attn_norm_w_va,
            .out_f16_va = ws.hq_s.va,
            .tap_bf16_va = 0,
            .hidden_size = H,
            .write_tap = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.final_norm_tap, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&l0n), null, q_pipe);
    } else {
        const g_ar: u32 = if (lay.is_sliding != 0) 1 else 3;
        const aar = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va,
            .partial_va = ws.hidden_s.va,
            .query_va = lay.attn_ar_q_va,
            .norm_w_va = if (ve.has_msgs) 0 else lay.attn_norm_w_va,
            .out_f32_va = ws.ar_qkv_s.va,
            .out_f16_va = if (ve.has_msgs) 0 else ws.hq_s.va,
            .m_tokens = B,
            .n_blocks = n_blocks.*,
            .num_queries = g_ar,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&aar), null, if (ve.has_msgs) q_par else q_pipe);

        if (ve.has_msgs) {
            const prep = abi.Hix2PrefillMsgPrepArgs{
                .ar_qkv_va = ws.ar_qkv_s.va,
                .messages_va = ws.messages_s.va,
                .out_cat_va = ws.cat_s.va,
                .m_tokens = B,
                .hidden_size = H,
                .num_streams = 3,
                .is_sliding = lay.is_sliding,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(q, k.msg_gate_prep, .{ B, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep), null, q_pipe);

            var wd_segs: [3]abi.Hix2BatchedDenseSeg = undefined;
            for (0..3) |s_i| {
                const wd_va = if (w8)
                    (lay.qkv_msg_wd_i8_va + @as(u64, s_i) * cfg.loop_gate_rank * (2 * H))
                else
                    (lay.qkv_msg_wd_va + @as(u64, s_i) * cfg.loop_gate_rank * (2 * H) * @sizeOf(u16));
                const wd_sc = if (w8)
                    (lay.qkv_msg_wd_scale_va + @as(u64, s_i) * cfg.loop_gate_rank * @sizeOf(f32))
                else
                    0;
                wd_segs[s_i] = .{
                    .x_va = ws.cat_s.va + @as(u64, s_i) * B * (2 * H) * @sizeOf(u16),
                    .w_va = wd_va,
                    .w_scale_va = wd_sc,
                    .out_va = ws.msg_glow_s.va + @as(u64, s_i) * B * cfg.loop_gate_rank * @sizeOf(f32),
                    .n_rows = cfg.loop_gate_rank,
                    .ldx = 2 * H,
                    .ldo = cfg.loop_gate_rank,
                    .out_f32 = 1,
                };
            }
            try submitBatchedDenseMulti(m.device, q, k, B, 2 * H, 1, &wd_segs, null);

            const mix = abi.Hix2PrefillMsgMixArgs{
                .ar_qkv_va = ws.ar_qkv_s.va,
                .messages_va = ws.messages_s.va,
                .g_low_va = ws.msg_glow_s.va,
                .w_forget_va = lay.qkv_msg_wf_va,
                .w_msg_va = lay.qkv_msg_wg_va,
                .norm_w_va = lay.attn_norm_w_va,
                .out_f16_va = ws.hq_s.va,
                .m_tokens = B,
                .hidden_size = H,
                .gate_rank = cfg.loop_gate_rank,
                .num_streams = 3,
                .is_sliding = lay.is_sliding,
                .rms_eps = cfg.rms_norm_eps,
            };
            try m.device.submitKernelEx(q, k.msg_gate_mix_norm, .{ B, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix), null, q_pipe);
        }
    }

    // Stage B: Multi-Segment Shared-Weight Batched Dense GEMV
    const one_stream = (lay.is_sliding != 0) and !ve.has_msgs;
    const hq_ptr = ws.hq_s.va;
    const hk_ptr = if (one_stream) ws.hq_s.va else (ws.hq_s.va + @as(u64, B) * H * @sizeOf(u16));
    const hv_ptr = if (one_stream) ws.hq_s.va else (ws.hq_s.va + 2 * @as(u64, B) * H * @sizeOf(u16));

    const b_segs = [_]abi.Hix2BatchedDenseSeg{
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_q_i8_va else lay.w_q_va, .w_scale_va = if (w8) lay.w_q_scale_va else 0, .out_va = ws.q_raw_s.va, .n_rows = q_ch, .ldx = H, .ldo = q_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_gate_i8_va else lay.w_gate_va, .w_scale_va = if (w8) lay.w_gate_scale_va else 0, .out_va = ws.gate_raw_s.va, .n_rows = q_ch, .ldx = H, .ldo = q_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_rel_i8_va else lay.w_rel_va, .w_scale_va = if (w8) lay.w_rel_scale_va else 0, .out_va = ws.rel_raw_s.va, .n_rows = nh * cfg.d_rel, .ldx = H, .ldo = nh * cfg.d_rel, .out_f32 = 0 },
        .{ .x_va = hk_ptr, .w_va = if (w8) lay.w_k_i8_va else lay.w_k_va, .w_scale_va = if (w8) lay.w_k_scale_va else 0, .out_va = ws.k_raw_s.va, .n_rows = kv_ch, .ldx = H, .ldo = kv_ch, .out_f32 = 0 },
        .{ .x_va = hv_ptr, .w_va = if (w8) lay.w_v_i8_va else lay.w_v_va, .w_scale_va = if (w8) lay.w_v_scale_va else 0, .out_va = ws.v_raw_s.va, .n_rows = kv_ch, .ldx = H, .ldo = kv_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_sink_i8_va else lay.w_sink_va, .w_scale_va = if (w8) lay.w_sink_scale_va else 0, .out_va = ws.sinks_s.va, .n_rows = nh, .ldx = H, .ldo = nh, .out_f32 = 1 },
    };
    try submitBatchedDenseMulti(m.device, q, k, B, H, 1, &b_segs, null);

    if (lay.is_sliding == 0) {
        const dyn_segs = [_]abi.Hix2BatchedDenseSeg{
            .{ .x_va = hk_ptr, .w_va = if (w8) lay.w_dyn_k_i8_va else lay.w_dyn_k_va, .w_scale_va = if (w8) lay.w_dyn_k_scale_va else 0, .out_va = ws.dyn_k_s.va, .n_rows = nkv * 4, .ldx = H, .ldo = nkv * 4, .out_f32 = 1 },
            .{ .x_va = hv_ptr, .w_va = if (w8) lay.w_dyn_v_i8_va else lay.w_dyn_v_va, .w_scale_va = if (w8) lay.w_dyn_v_scale_va else 0, .out_va = ws.dyn_v_s.va, .n_rows = nkv * 4, .ldx = H, .ldo = nkv * 4, .out_f32 = 1 },
        };
        try submitBatchedDenseMultiEx(m.device, q, k, B, H, 0, &dyn_segs, null, q_par);
    }

    // Stage C1: Paged KV Prep + State Update
    const kp = abi.Hix2BatchedKvPrepArgs{
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .k_state_va = m.pager.kStateVaForSeq(v, 0),
        .v_state_va = m.pager.vStateVaForSeq(v, 0),
        .k_w_va = lay.k_conv_w_va,
        .v_w_va = lay.v_conv_w_va,
        .dyn_k_va = ws.dyn_k_s.va,
        .dyn_v_va = ws.dyn_v_s.va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = m.pager.blockTableVaForSeq(v, 0),
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .m_batch = B,
        .num_kv_heads = nkv,
        .head_dim = D,
        .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
        .window = ve.window,
        .kv_mode = @intFromEnum(kv_mode),
        .block_size = PagerMod.BLOCK_SIZE,
        .max_l_blocks = max_l_blocks,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rms_eps = cfg.rms_norm_eps,
    };
    try m.device.submitKernelEx(q, k.kv_prep_paged, .{ nkv, B, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null, q_pipe);

    // Stage C2+C3: Split-KV Paged Attention (Infinity Cache L3 Multi-Query on shared-prefix full attention)
    var max_splits_launch: u32 = 1;
    var override_splits: u32 = 0;
    const use_l3_mq = (ve.window == 0) and (shared_prefix_tokens >= 256) and (B >= 2) and (B <= 8);
    if (use_l3_mq) {
        var max_pos_b: u32 = 0;
        for (seq_pos) |sp| {
            if (sp > max_pos_b) max_pos_b = sp;
        }
        const split_kv = decode.computeSplitKv(max_pos_b, 0);
        const num_splits_mq = max_pos_b / split_kv + 1;
        if (num_splits_mq > ws.max_splits) return error.OutOfMemory;
        override_splits = num_splits_mq;
        const mq_args = abi.Hix2DecodeL3MqSplitArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = m.pager.blockTableVaForSeq(v, 0),
            .seq_pos_va = ws.seq_pos_s.va,
            .seq_ids_va = ws.seq_ids_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .split_o_va = ws.split_o_s.va,
            .m_queries = B,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = 0,
            .kv_mode = @intFromEnum(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .max_l_blocks = max_l_blocks,
            .max_splits = ws.max_splits,
            .num_splits = num_splits_mq,
            .split_kv = split_kv,
            .base_lo = 0,
            .shared_prefix_tokens = shared_prefix_tokens,
            .pad = 0,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        const mq_k = if (B <= 4)
            (if (kv_mode == .fp16) k.decode_l3_mq4_fp16 else k.decode_l3_mq4_i8)
        else
            (if (kv_mode == .fp16) k.decode_l3_mq8_fp16 else k.decode_l3_mq8_i8);
        try m.device.submitKernelEx(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null, q_pipe);
    } else {
        for (seq_pos) |sp| {
            const lo_tok: u32 = if (ve.window > 0 and sp >= ve.window) (sp - ve.window + 1) else 0;
            const sk = decode.computeSplitKv(sp, ve.window);
            const base_lo = (lo_tok / sk) * sk;
            const ns = if (sp >= base_lo) ((sp - base_lo) / sk + 1) else 1;
            if (ns > max_splits_launch) max_splits_launch = ns;
        }
        if (max_splits_launch > ws.max_splits) return error.OutOfMemory;

        const sp_args = abi.Hix2BatchedAttnSplitArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = m.pager.blockTableVaForSeq(v, 0),
            .seq_pos_va = ws.seq_pos_s.va,
            .seq_ids_va = ws.seq_ids_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .split_o_va = ws.split_o_s.va,
            .m_batch = B,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = ve.window,
            .kv_mode = @intFromEnum(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .max_l_blocks = max_l_blocks,
            .max_splits = ws.max_splits,
            .pad = 0,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        try m.device.submitKernelEx(q, k.rel_attn_split, .{ nh, max_splits_launch, B }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp_args), null, q_pipe);
    }

    const rd_args = abi.Hix2BatchedAttnReduceArgs{
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .sinks_va = ws.sinks_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .out_va = ws.attn_out_s.va,
        .m_batch = B,
        .num_heads = nh,
        .head_dim = D,
        .window = ve.window,
        .max_splits = ws.max_splits,
        .override_num_splits = override_splits,
    };
    try m.device.submitKernelEx(q, k.rel_attn_reduce, .{ nh, B, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd_args), null, q_pipe);

    // Stage D1: O_proj
    const o_seg = [_]abi.Hix2BatchedDenseSeg{
        .{
            .x_va = ws.attn_out_s.va,
            .w_va = if (w8) lay.w_o_i8_va else lay.w_o_va,
            .w_scale_va = if (w8) lay.w_o_scale_va else 0,
            .out_va = if (o_out_f32) ws.moe_sum_s.va else ws.o_out_s.va,
            .n_rows = H,
            .ldx = q_ch,
            .ldo = H,
            .out_f32 = if (o_out_f32) 1 else 0,
        },
    };
    try submitBatchedDenseMulti(m.device, q, k, B, q_ch, 1, &o_seg, null);
}

fn submitBatchedMoeBody(
    m: *const decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    lay: *const abi.Hix2LayerDesc,
    sub_b: u32,
    router_ids_va: u64,
    ln2_va: u64,
    expert_outs_va: u64,
) !void {
    const H: u32 = cfg.hidden_size;
    const inter: u32 = m.inter_local;
    const top_k: u32 = cfg.num_experts_per_tok;
    const emod = lay.expert_mod;
    const pairs: u32 = sub_b * top_k;

    const grp_a = abi.Hix2BatchedMoeGroupArgs{
        .router_ids_va = router_ids_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .m_batch = sub_b,
        .top_k = top_k,
        .expert_mod = emod,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null, q_pipe);

    const fw1 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ln2_va,
        .experts_desc_va = lay.experts_w13_va,
        .router_ids_va = router_ids_va,
        .y_rot_va = ws.x_rot_s.va,
        .pairs = pairs,
        .x_src_div = top_k,
        .expert_mod = emod,
        .k_len = H,
        .k_pad = H,
        .use_swiglu = 0,
        .gate_cap = cfg.mlp_gate_softcap,
        .up_cap = cfg.mlp_up_softcap,
        .col_off = 0,
        .act_off = 0,
    };
    try m.device.submitKernelEx(q, k.moe_fwht_scale, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null, q_par);

    const hm1 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = ws.x_rot_s.va,
        .experts_desc_va = lay.experts_w13_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .out_f16_va = ws.gu_s.va,
        .out_stride = 2 * inter,
        .max_row_tiles = ws.max_tiles_w13,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernelEx(q, k.hi2_moe, .{ ws.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1), null, q_pipe);
    if (lay.experts_w3_va != 0) {
        var hm1_w3 = hm1;
        hm1_w3.experts_desc_va = lay.experts_w3_va;
        try m.device.submitKernelEx(q, k.hi2_moe, .{ ws.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1_w3), null, q_par);
    }

    const fw2 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ws.gu_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .router_ids_va = router_ids_va,
        .y_rot_va = ws.x_rot_s.va,
        .pairs = pairs,
        .x_src_div = 1,
        .expert_mod = emod,
        .k_len = inter,
        .k_pad = m.tp_k_pad,
        .use_swiglu = 1,
        .gate_cap = cfg.mlp_gate_softcap,
        .up_cap = cfg.mlp_up_softcap,
        .col_off = m.tp_col_off,
        .act_off = m.tp_act_off,
    };
    try m.device.submitKernelEx(q, k.moe_fwht_scale, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

    const hm2 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = ws.x_rot_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .out_f16_va = expert_outs_va,
        .out_stride = H,
        .max_row_tiles = ws.max_tiles_w2,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernelEx(q, k.hi2_moe, .{ ws.max_tiles_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm2), null, q_pipe);
}

fn submitVisitD2ToRouter(
    m: *decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    dense_mode: u32,
    o_out_f32: bool,
    B: u32,
    v: usize,
    n_blocks: *u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const bs_stride: u32 = @intCast(ws.max_batch * H);
    const h_grid: u32 = (H + 255) / 256;
    const w8 = (dense_mode == abi.HIX2_DENSE_MODE_W8A16);

    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];

    // Stage D2: Fused post_attn SConv + state commit + boundary block save + residual
    const scr = abi.Hix2BatchedSconvResArgs{
        .o_out_va = if (o_out_f32) ws.moe_sum_s.va else ws.o_out_s.va,
        .attn_state_va = m.pager.attnStateVaForSeq(v, 0),
        .conv_w_va = lay.post_attn_conv_w_va,
        .hidden_va = ws.hidden_s.va,
        .residual_va = ws.residual_s.va,
        .block_states_va = ws.block_states_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .m_batch = B,
        .hidden_size = H,
        .is_boundary = lay.is_boundary,
        .n_blocks = n_blocks.*,
        .block_stride_elems = bs_stride,
        .pad = 0,
    };
    const d2_k = if (o_out_f32) (k.sconv_res_attn_f32 orelse return error.KernelNotLoaded) else k.sconv_res;
    try m.device.submitKernelEx(q, d2_k, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null, q_pipe);
    if (lay.is_boundary != 0) n_blocks.* += 1;

    // Stage D3
    const mar_d3 = abi.Hix2PrefillAttnResArgs{
        .block_states_va = ws.block_states_s.va,
        .partial_va = ws.residual_s.va,
        .query_va = lay.mlp_ar_q_va,
        .norm_w_va = if (ve.has_msgs) 0 else lay.post_attn_norm_w_va,
        .out_f32_va = ws.ar_qkv_s.va,
        .out_f16_va = if (ve.has_msgs) 0 else ws.ln2_s.va,
        .m_tokens = B,
        .n_blocks = n_blocks.*,
        .num_queries = 1,
        .hidden_size = H,
        .block_stride_elems = bs_stride,
        .tok_stride_elems = H,
        .eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar_d3), null, q_pipe);

    if (ve.has_msgs) {
        const m3_va = ws.messages_s.va + 3 * @as(u64, B) * H * @sizeOf(f32);
        const prep_m = abi.Hix2PrefillMsgPrepArgs{
            .ar_qkv_va = ws.ar_qkv_s.va,
            .messages_va = m3_va,
            .out_cat_va = ws.cat_s.va,
            .m_tokens = B,
            .hidden_size = H,
            .num_streams = 1,
            .is_sliding = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.msg_gate_prep, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep_m), null, q_pipe);

        const mwd_seg = [_]abi.Hix2BatchedDenseSeg{
            .{
                .x_va = ws.cat_s.va,
                .w_va = if (w8) lay.mlp_msg_wd_i8_va else lay.mlp_msg_wd_va,
                .w_scale_va = if (w8) lay.mlp_msg_wd_scale_va else 0,
                .out_va = ws.msg_glow_s.va,
                .n_rows = cfg.loop_gate_rank,
                .ldx = 2 * H,
                .ldo = cfg.loop_gate_rank,
                .out_f32 = 1,
            },
        };
        try submitBatchedDenseMulti(m.device, q, k, B, 2 * H, 1, &mwd_seg, null);

        const mix_m = abi.Hix2PrefillMsgMixArgs{
            .ar_qkv_va = ws.ar_qkv_s.va,
            .messages_va = m3_va,
            .g_low_va = ws.msg_glow_s.va,
            .w_forget_va = lay.mlp_msg_wf_va,
            .w_msg_va = lay.mlp_msg_wg_va,
            .norm_w_va = lay.post_attn_norm_w_va,
            .out_f16_va = ws.ln2_s.va,
            .m_tokens = B,
            .hidden_size = H,
            .gate_rank = cfg.loop_gate_rank,
            .num_streams = 1,
            .is_sliding = 0,
            .rms_eps = cfg.rms_norm_eps,
        };
        try m.device.submitKernelEx(q, k.msg_gate_mix_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix_m), null, q_pipe);
    }

    // Stage D4 + E: Router + Zero-Sync Grouped HI2 MoE (with optional 3-tier expert pager + lookahead)
    const rtr = abi.Hix2RouterPrefillArgs{
        .x_va = ws.ln2_s.va,
        .w_router_va = lay.w_router_va,
        .bias_va = lay.router_bias_va,
        .out_ids_va = ws.router_ids_s.va,
        .out_weights_va = ws.router_wts_s.va,
        .m_tokens = B,
        .hidden_size = H,
        .num_experts = cfg.n_routed_experts,
        .top_k = top_k,
        .route_scale = cfg.route_scale,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.moe_router_topk8_prefill, .{ B, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr), null, q_pipe);
}

fn submitVisitLookaheadRouter(
    m: *decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    v: usize,
) !void {
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const next_lay = &m.layer_descs[PagerMod.VISIT_TABLE[v + 1].layer_idx];
    const pred_rtr = abi.Hix2RouterPrefillArgs{
        .x_va = ws.ln2_s.va,
        .w_router_va = next_lay.w_router_va,
        .bias_va = next_lay.router_bias_va,
        .out_ids_va = ws.pred_rids_s.va,
        .out_weights_va = ws.pred_rwts_s.va,
        .m_tokens = 1,
        .hidden_size = H,
        .num_experts = cfg.n_routed_experts,
        .top_k = top_k,
        .route_scale = cfg.route_scale,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.moe_router_topk8_prefill, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pred_rtr), null, q_par);
}

fn submitBatchedMoeWeightedSum(
    m: *const decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    B: u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (B + 31) / 32;
    const mws_k = k.moe_weighted_sum_f32 orelse return error.KernelNotLoaded;
    const mw = MoeWeightedSumF32Args{
        .expert_outs_va = ws.expert_outs_s.va,
        .router_wts_va = ws.router_wts_s.va,
        .out_f32_va = ws.moe_sum_s.va,
        .m_tokens = B,
        .hidden_size = H,
        .top_k = top_k,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, mws_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null, q_pipe);
}

fn submitVisitD2ToMoE(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    dense_mode: u32,
    o_out_f32: bool,
    B: u32,
    v: usize,
    n_blocks: *u32,
) !void {
    try submitVisitD2ToRouter(m, ws, q, k, dense_mode, o_out_f32, B, v, n_blocks);

    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const emod = lay.expert_mod;

    if (m.expert_pager) |*ep| {
        const b_usize: usize = @intCast(B);
        const tk_usize: usize = @intCast(top_k);
        const rids_len = b_usize * tk_usize;
        if (rids_len > m.host_rids.len) return error.InvalidBatchSize;

        const do_lookahead = m.moe_lookahead and B == 1 and (v + 1) < PagerMod.NUM_VISITS and
            PagerMod.VISIT_TABLE[v + 1].layer_idx != ve.layer_idx;
        if (do_lookahead) {
            try submitVisitLookaheadRouter(m, ws, q, k, v);
        }

        try m.device.submitBarrier(q, &.{}, sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);

        const rids_host = m.host_rids[0..rids_len];
        try m.device.copyD2H(std.mem.sliceAsBytes(rids_host), ws.arena.buf, ws.router_ids_s.offset);
        if (do_lookahead) {
            try m.device.copyD2H(std.mem.sliceAsBytes(m.host_pred_rids[0..tk_usize]), ws.arena.buf, ws.pred_rids_s.offset);
        }

        const cap_slots = ep.layerVramSlots(ve.layer_idx);
        const uniq_n = decode.dedupU32ModInto(rids_host, emod, m.host_uniq_eids);
        if (uniq_n <= cap_slots) {
            try ep.prepareLayerExperts(ve.layer_idx, m.host_uniq_eids[0..uniq_n], q);
            if (do_lookahead) {
                const next_lay_idx = PagerMod.VISIT_TABLE[v + 1].layer_idx;
                const pred_emod = m.layer_descs[next_lay_idx].expert_mod;
                const pred_uniq_n = decode.dedupU32ModInto(m.host_pred_rids[0..tk_usize], pred_emod, m.host_pred_uniq);
                ep.prefetchLayerExperts(next_lay_idx, m.host_pred_uniq[0..pred_uniq_n]) catch {};
            }
            try submitBatchedMoeBody(m, ws, q, k, lay, B, ws.router_ids_s.va, ws.ln2_s.va, ws.expert_outs_s.va);
        } else {
            var sub_start: usize = 0;
            while (sub_start < b_usize) {
                if (sub_start > 0) {
                    try m.device.submitBarrier(q, &.{}, sig);
                    try m.device.waitSignal(q, sig, 10_000_000_000);
                }
                var sub_end: usize = sub_start + 1;
                var sub_uniq_n = decode.dedupU32ModInto(rids_host[sub_start * tk_usize .. sub_end * tk_usize], emod, m.host_uniq_eids);
                if (sub_uniq_n > cap_slots) return error.TooManyActiveExperts;
                while (sub_end < b_usize) {
                    const next_uniq_n = decode.dedupU32ModInto(rids_host[sub_start * tk_usize .. (sub_end + 1) * tk_usize], emod, m.host_uniq_eids);
                    if (next_uniq_n > cap_slots) break;
                    sub_uniq_n = next_uniq_n;
                    sub_end += 1;
                }
                sub_uniq_n = decode.dedupU32ModInto(rids_host[sub_start * tk_usize .. sub_end * tk_usize], emod, m.host_uniq_eids);
                try ep.prepareLayerExperts(ve.layer_idx, m.host_uniq_eids[0..sub_uniq_n], q);
                const sub_b: u32 = @intCast(sub_end - sub_start);
                try submitBatchedMoeBody(
                    m,
                    ws,
                    q,
                    k,
                    lay,
                    sub_b,
                    ws.router_ids_s.va + @as(u64, sub_start * tk_usize) * @sizeOf(u32),
                    ws.ln2_s.va + @as(u64, sub_start * H) * @sizeOf(u16),
                    ws.expert_outs_s.va + @as(u64, sub_start * tk_usize * H) * @sizeOf(u16),
                );
                sub_start = sub_end;
            }
        }
        return;
    }

    try submitBatchedMoeBody(m, ws, q, k, lay, B, ws.router_ids_s.va, ws.ln2_s.va, ws.expert_outs_s.va);
}

fn uploadMetaH2D(
    device: hal.DeviceHAL,
    ws: *const BatchedDecodeWorkspace,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
) !void {
    const stride = ws.meta_stride_u32;
    const total_u32 = 2 * stride + seq_ids.len;
    if (3 * stride <= 768) {
        var packed_meta: [768]u32 = undefined;
        @memcpy(packed_meta[0..tokens.len], tokens);
        @memcpy(packed_meta[stride..][0..seq_pos.len], seq_pos);
        @memcpy(packed_meta[2 * stride ..][0..seq_ids.len], seq_ids);
        try device.copyH2D(ws.arena.buf, ws.meta_s.offset, std.mem.sliceAsBytes(packed_meta[0..total_u32]));
    } else {
        try device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));
        try device.copyH2D(ws.arena.buf, ws.seq_pos_s.offset, std.mem.sliceAsBytes(seq_pos));
        try device.copyH2D(ws.arena.buf, ws.seq_ids_s.offset, std.mem.sliceAsBytes(seq_ids));
    }
}

pub fn runBatchedDecodeStepWithSampling(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    sampling_per_slot: ?[]const prefill.SamplingParams,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    const B_usize = tokens.len;
    if (B_usize == 0 or B_usize > ws.max_batch) return error.InvalidArgs;
    if (seq_pos.len != B_usize or seq_ids.len != B_usize or out_tokens.len != B_usize) return error.InvalidArgs;
    if (sampling_per_slot) |sps| {
        if (sps.len != B_usize) return error.InvalidArgs;
    }
    errdefer if (m.expert_pager) |*ep| ep.unpinAllLayers();

    const B: u32 = @intCast(B_usize);
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const bs_stride: u32 = @intCast(ws.max_batch * H);
    const h_grid: u32 = (H + 255) / 256;

    try uploadMetaH2D(m.device, ws, tokens, seq_pos, seq_ids);

    const v_size: u32 = m.vocab_local;
    const stoch_mask = computeStochasticMask(sampling_per_slot, B_usize);
    const sampling_sig = computeSamplingSig(sampling_per_slot, B_usize);
    const any_stochastic = (stoch_mask != 0);

    var graph_entry: ?*BatchedGraphEntry = null;
    var graph_hit = false;
    var capturing = false;
    if (ws.enable_graphs and m.expert_pager == null and B_usize <= 32) {
        const splits = computeBatchMaxSplits(seq_pos, shared_prefix_tokens);
        const key = BatchedGraphKey{
            .batch_size = B,
            .kv_mode = kv_mode,
            .dense_mode = dense_mode,
            .o_out_f32 = false,
            .tp_world = 1,
            .need_full_logits = false,
            .shared_prefix_tokens = shared_prefix_tokens,
            .full_max_splits = splits.full,
            .full_split_kv = splits.full_split_kv,
            .win_max_splits = splits.win,
            .stochastic_mask = stoch_mask,
            .sampling_sig = sampling_sig,
        };
        const ent = try ws.graph_cache.acquire(m.device, m.dev_idx, key, &graph_hit);
        graph_entry = ent;
        if (!graph_hit) {
            try m.device.beginGraphCapture(q, &ent.graph);
            capturing = true;
        }
    }
    errdefer if (capturing) {
        m.device.endGraphCapture(q) catch {};
        if (graph_entry) |ent| ws.graph_cache.invalidate(ent);
    };

    if (!graph_hit) {
        const emb_args = abi.Hix2PrefillEmbedArgs{
            .tokens_va = ws.tokens_s.va,
            .embed_table_va = m.embed_table_va,
            .embed_norm_w_va = m.state_struct.embed_norm_w_va,
            .out_hidden_va = ws.hidden_s.va,
            .m_tokens = B,
            .hidden_size = H,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.embed_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null, q_pipe);

        var n_blocks: u32 = 0;
        var n_pre: u32 = 0;
        var n_prev: u32 = 0;

        for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
            const lay = &m.layer_descs[ve.layer_idx];

            try submitVisitPreD1(m, ws, q, k, kv_mode, dense_mode, false, B, seq_pos, shared_prefix_tokens, v, &n_blocks, &n_pre, &n_prev);
            try submitVisitD2ToMoE(m, ws, q, sig, k, dense_mode, false, B, v, &n_blocks);

            const macc = abi.Hix2BatchedMoeAccumSconvResArgs{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .mlp_state_va = m.pager.mlpStateVaForSeq(v, 0),
                .conv_w_va = lay.post_mlp_conv_w_va,
                .residual_va = ws.residual_s.va,
                .hidden_va = ws.hidden_s.va,
                .seq_pos_va = ws.seq_pos_s.va,
                .seq_ids_va = ws.seq_ids_s.va,
                .m_batch = B,
                .hidden_size = H,
                .top_k = top_k,
                .pad = 0,
            };
            try m.device.submitKernelEx(q, k.moe_accum_sconv_res, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&macc), null, q_pipe);
        }

        // Final AttnRes -> Final RMSNorm -> LM head -> Softcap + Argmax/Sample
        const far = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va,
            .partial_va = ws.hidden_s.va,
            .query_va = m.final_ar_q_va,
            .norm_w_va = 0,
            .out_f32_va = ws.ar_qkv_s.va,
            .out_f16_va = 0,
            .m_tokens = B,
            .n_blocks = n_blocks,
            .num_queries = 1,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null, q_pipe);

        const fn_args = abi.Hix2PrefillFinalNormArgs{
            .in_f32_va = ws.ar_qkv_s.va,
            .norm_w_va = m.final_norm_w_va,
            .out_f16_va = ws.hq_s.va,
            .tap_bf16_va = 0,
            .hidden_size = H,
            .write_tap = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.final_norm_tap, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null, q_pipe);

        const lm_seg = [_]abi.Hix2BatchedDenseSeg{
            .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .w_scale_va = 0, .out_va = ws.logits_s.va, .n_rows = v_size, .ldx = H, .ldo = v_size, .out_f32 = 1 },
        };
        try submitBatchedDenseMulti(m.device, q, k, B, H, 1, &lm_seg, null);

        const use_two_stage = (v_size >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null);
        if (!any_stochastic) {
            if (use_two_stage) {
                try prefill.submitTwoStageArgmax(
                    m.device,
                    q,
                    k.softcap_argmax_part.?,
                    k.softcap_argmax_final.?,
                    ws.logits_s.va,
                    v_size,
                    ws.argmax_part_val_s.va,
                    ws.argmax_part_idx_s.va,
                    ws.out_tok_s.va,
                    0,
                    v_size,
                    B_usize,
                    SOFTCAP,
                    if (capturing) null else sig,
                    q_sync,
                );
            } else {
                const sc_args = abi.Hix2BatchedSoftcapArgmaxArgs{
                    .logits_va = ws.logits_s.va,
                    .out_tok_va = ws.out_tok_s.va,
                    .m_batch = B,
                    .vocab_size = v_size,
                    .softcap = SOFTCAP,
                    .pad = 0,
                };
                try m.device.submitKernelEx(q, k.softcap_argmax, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), if (capturing) null else sig, q_sync);
            }
        } else {
            const sps = sampling_per_slot.?;
            const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
            const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (v_size + 1023) / 1024) else 0;
            var any_two_stage = false;
            for (sps, 0..) |sp, bi| {
                const end_sig: ?*hal.Signal = if (!capturing and B_usize == 1 and (sp.temperature > 0.0 or !use_two_stage)) sig else null;
                const s_opts = if (B_usize == 1 and (sp.temperature > 0.0 or !use_two_stage))
                    q_sync
                else
                    hal.DispatchOpts{ .barrier = (bi == 0), .flush_doorbell = false };
                const l_va = ws.logits_s.va + @as(u64, bi) * v_size * @sizeOf(f32);
                const o_va = ws.out_tok_s.va + @as(u64, bi) * @sizeOf(u32);
                if (sp.temperature > 0.0) {
                    const s_args = abi.Hix2SampleLogitsArgs{
                        .logits_va = l_va,
                        .out_tok_va = o_va,
                        .vocab_size = v_size,
                        .top_k = sp.top_k,
                        .softcap = SOFTCAP,
                        .temperature = sp.temperature,
                        .top_p = sp.top_p,
                        .rand_u01 = prefill.randU01FromSeed(sp.seed, seq_pos[bi]),
                    };
                    try m.device.submitKernelEx(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig, s_opts);
                    if (capturing) {
                        try graph_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
                    }
                } else if (use_two_stage) {
                    any_two_stage = true;
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = l_va,
                        .part_val_va = ws.argmax_part_val_s.va + @as(u64, bi) * 64 * 4,
                        .part_idx_va = ws.argmax_part_idx_s.va + @as(u64, bi) * 64 * 4,
                        .vocab_size = v_size,
                        .softcap = SOFTCAP,
                    };
                    try m.device.submitKernelEx(q, k.softcap_argmax_part.?, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, s_opts);
                } else {
                    const sc_args = abi.Hix2BatchedSoftcapArgmaxArgs{
                        .logits_va = l_va,
                        .out_tok_va = o_va,
                        .m_batch = 1,
                        .vocab_size = v_size,
                        .softcap = SOFTCAP,
                        .pad = 0,
                    };
                    try m.device.submitKernelEx(q, k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig, s_opts);
                }
            }
            if (any_two_stage) {
                var first_s2 = true;
                for (sps, 0..) |sp, bi| {
                    if (sp.temperature > 0.0) continue;
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = ws.argmax_part_val_s.va + @as(u64, bi) * 64 * 4,
                        .part_idx_va = ws.argmax_part_idx_s.va + @as(u64, bi) * 64 * 4,
                        .out_tok_va = ws.out_tok_s.va + @as(u64, bi) * @sizeOf(u32),
                        .out_val_va = 0,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try m.device.submitKernelEx(q, k.softcap_argmax_final.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, .{ .barrier = first_s2, .flush_doorbell = false });
                    first_s2 = false;
                }
            }
            if ((B_usize > 1 or any_two_stage) and !capturing) {
                try m.device.submitBarrier(q, &.{}, sig);
            }
        }
        if (capturing) {
            try m.device.endGraphCapture(q);
            capturing = false;
            ws.graph_captures += 1;
        }
    }

    if (graph_entry) |ent| {
        if (graph_hit) ws.graph_hits += 1;
        if (any_stochastic) {
            var rand_arr: [32]f32 = @splat(0.0);
            const sps = sampling_per_slot.?;
            for (sps[0..B_usize], 0..) |sp, bi| {
                if (sp.temperature > 0.0) {
                    rand_arr[bi] = prefill.randU01FromSeed(sp.seed, seq_pos[bi]);
                }
            }
            ent.graph.applyPatches(&.{}, rand_arr[0..B_usize]);
        }
        try m.device.replayGraph(q, &ent.graph, sig);
    }
    try m.device.waitSignal(q, sig, 10_000_000_000);
    if (m.expert_pager) |*ep| ep.unpinAllLayers();

    try m.device.copyD2H(std.mem.sliceAsBytes(out_tokens), ws.arena.buf, ws.out_tok_s.offset);
    if (out_logits) |olg| {
        std.debug.assert(olg.len == B_usize * @as(usize, v_size));
        try m.device.copyD2H(std.mem.sliceAsBytes(olg), ws.arena.buf, ws.logits_s.offset);
    }
}

pub fn runBatchedDecodeStepTp(
    models: []const *decode.MegaModel,
    workspaces: []const *BatchedDecodeWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const BatchedDecodeKernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    sampling_per_slot: ?[]const prefill.SamplingParams,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    const w = models.len;
    if (w == 0 or w > 8 or w != workspaces.len or w != queues.len or w != sigs.len or w != kernels.len) {
        return error.InvalidArgs;
    }
    if (w != tp_group.world) return error.InvalidArgs;
    const B_usize = tokens.len;
    if (B_usize == 0 or B_usize > workspaces[0].max_batch) return error.InvalidArgs;
    if (seq_pos.len != B_usize or seq_ids.len != B_usize or out_tokens.len != B_usize) return error.InvalidArgs;
    if (sampling_per_slot) |sps| {
        if (sps.len != B_usize) return error.InvalidArgs;
    }
    if (w == 1 and out_logits == null) {
        return runBatchedDecodeStepWithSampling(
            models[0],
            workspaces[0],
            queues[0],
            &sigs[0],
            kernels[0],
            kv_mode,
            dense_mode,
            tokens,
            seq_pos,
            seq_ids,
            shared_prefix_tokens,
            sampling_per_slot,
            out_tokens,
            null,
        );
    }
    errdefer for (models) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    };

    const B: u32 = @intCast(B_usize);
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const bs_stride: u32 = @intCast(workspaces[0].max_batch * H);
    const h_grid: u32 = (H + 255) / 256;

    var moe_sum_vas: [8]u64 = undefined;
    var val_vas: [8]u64 = undefined;
    var idx_vas: [8]u64 = undefined;
    var out_tok_vas: [8]u64 = undefined;
    var vocab_offsets: [8]u32 = undefined;
    var n_blocks: [8]u32 = @splat(0);
    var n_pre: [8]u32 = @splat(0);
    var n_prev: [8]u32 = @splat(0);

    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        moe_sum_vas[r] = ws.moe_sum_s.va;
        val_vas[r] = ws.argmax_val_s.va;
        idx_vas[r] = ws.argmax_idx_s.va;
        out_tok_vas[r] = ws.out_tok_s.va;
        vocab_offsets[r] = m.vocab_start;

        try uploadMetaH2D(m.device, ws, tokens, seq_pos, seq_ids);
    }

    var any_stochastic = false;
    if (sampling_per_slot) |sps| {
        for (sps) |sp| {
            if (sp.temperature > 0.0) {
                any_stochastic = true;
                break;
            }
        }
    }
    const need_full_logits = any_stochastic or (out_logits != null);

    var use_graphs = workspaces[0].enable_graphs and models[0].expert_pager == null and (B_usize <= 32);
    for (1..w) |r| {
        if (!workspaces[r].enable_graphs or models[r].expert_pager != null) use_graphs = false;
    }

    var tp_entries: [8]*BatchedGraphEntry = undefined;
    var tp_hits: [8]bool = @splat(false);
    var tp_all_hit = use_graphs;
    var tp_capturing: [8]bool = @splat(false);
    if (use_graphs) {
        const splits = computeBatchMaxSplits(seq_pos, shared_prefix_tokens);
        const tp_key = BatchedGraphKey{
            .batch_size = B,
            .kv_mode = kv_mode,
            .dense_mode = dense_mode,
            .o_out_f32 = (w > 1),
            .tp_world = @intCast(w),
            .need_full_logits = need_full_logits,
            .shared_prefix_tokens = shared_prefix_tokens,
            .full_max_splits = splits.full,
            .full_split_kv = splits.full_split_kv,
            .win_max_splits = splits.win,
            .stochastic_mask = 0,
            .sampling_sig = 0,
        };
        for (0..w) |r| {
            tp_entries[r] = try workspaces[r].graph_cache.acquire(models[r].device, models[r].dev_idx, tp_key, &tp_hits[r]);
            if (!tp_hits[r]) tp_all_hit = false;
        }
        if (!tp_all_hit) {
            for (0..w) |r| {
                try models[r].device.beginGraphCapture(queues[r], &tp_entries[r].graph);
                tp_capturing[r] = true;
            }
        }
    }
    errdefer {
        for (0..w) |r| {
            if (tp_capturing[r]) {
                models[r].device.endGraphCapture(queues[r]) catch {};
                workspaces[r].graph_cache.invalidate(tp_entries[r]);
            }
        }
    }

    if (!use_graphs or !tp_all_hit) {
        const cap = !tp_all_hit and use_graphs;
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const emb_args = abi.Hix2PrefillEmbedArgs{
                .tokens_va = ws.tokens_s.va,
                .embed_table_va = m.embed_table_va,
                .embed_norm_w_va = m.state_struct.embed_norm_w_va,
                .out_hidden_va = ws.hidden_s.va,
                .m_tokens = B,
                .hidden_size = H,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.embed_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null, q_pipe);
        }

        for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
            for (0..w) |r| {
                try submitVisitPreD1(
                    models[r],
                    workspaces[r],
                    queues[r],
                    kernels[r],
                    kv_mode,
                    dense_mode,
                    (w > 1),
                    B,
                    seq_pos,
                    shared_prefix_tokens,
                    v,
                    &n_blocks[r],
                    &n_pre[r],
                    &n_prev[r],
                );
            }
            if (w > 1) {
                try tp_group.allReduceF32Async(moe_sum_vas[0..w], moe_sum_vas[0..w], B_usize * H, queues[0..w]);
            }
            if (w > 1 and models[0].expert_pager != null) {
                const tk_usize: usize = @intCast(top_k);
                const rids_len = B_usize * tk_usize;
                if (rids_len > models[0].host_rids.len) return error.InvalidBatchSize;
                const do_lookahead = models[0].moe_lookahead and B == 1 and (v + 1) < PagerMod.NUM_VISITS and
                    PagerMod.VISIT_TABLE[v + 1].layer_idx != ve.layer_idx;

                for (0..w) |r| {
                    try submitVisitD2ToRouter(models[r], workspaces[r], queues[r], kernels[r], dense_mode, true, B, v, &n_blocks[r]);
                    if (do_lookahead) {
                        try submitVisitLookaheadRouter(models[r], workspaces[r], queues[r], kernels[r], v);
                    }
                    try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                }
                for (0..w) |r| {
                    try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                }

                const rids_host = models[0].host_rids[0..rids_len];
                try models[0].device.copyD2H(std.mem.sliceAsBytes(rids_host), workspaces[0].arena.buf, workspaces[0].router_ids_s.offset);
                if (do_lookahead) {
                    try models[0].device.copyD2H(std.mem.sliceAsBytes(models[0].host_pred_rids[0..tk_usize]), workspaces[0].arena.buf, workspaces[0].pred_rids_s.offset);
                }

                const emod = models[0].layer_descs[ve.layer_idx].expert_mod;
                const cap_slots = models[0].expert_pager.?.layerVramSlots(ve.layer_idx);
                const uniq_n = decode.dedupU32ModInto(rids_host, emod, models[0].host_uniq_eids);
                if (uniq_n <= cap_slots) {
                    var pred_uniq_n: usize = 0;
                    var next_lay_idx: usize = 0;
                    if (do_lookahead) {
                        next_lay_idx = PagerMod.VISIT_TABLE[v + 1].layer_idx;
                        const pred_emod = models[0].layer_descs[next_lay_idx].expert_mod;
                        pred_uniq_n = decode.dedupU32ModInto(models[0].host_pred_rids[0..tk_usize], pred_emod, models[0].host_pred_uniq);
                    }
                    for (0..w) |r| {
                        const m = models[r];
                        const ws = workspaces[r];
                        const k = kernels[r];
                        const lay = &m.layer_descs[ve.layer_idx];
                        var ep_r = &m.expert_pager.?;
                        try ep_r.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..uniq_n], queues[r]);
                        if (do_lookahead) {
                            ep_r.prefetchLayerExperts(next_lay_idx, models[0].host_pred_uniq[0..pred_uniq_n]) catch {};
                        }
                        try submitBatchedMoeBody(m, ws, queues[r], k, lay, B, ws.router_ids_s.va, ws.ln2_s.va, ws.expert_outs_s.va);
                        try submitBatchedMoeWeightedSum(m, ws, queues[r], k, B);
                    }
                } else {
                    var sub_start: usize = 0;
                    while (sub_start < B_usize) {
                        if (sub_start > 0) {
                            for (0..w) |r| try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                            for (0..w) |r| try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                        }
                        var sub_end: usize = sub_start + 1;
                        var sub_uniq_n = decode.dedupU32ModInto(rids_host[sub_start * tk_usize .. sub_end * tk_usize], emod, models[0].host_uniq_eids);
                        if (sub_uniq_n > cap_slots) return error.TooManyActiveExperts;
                        while (sub_end < B_usize) {
                            const next_uniq_n = decode.dedupU32ModInto(rids_host[sub_start * tk_usize .. (sub_end + 1) * tk_usize], emod, models[0].host_uniq_eids);
                            if (next_uniq_n > cap_slots) break;
                            sub_uniq_n = next_uniq_n;
                            sub_end += 1;
                        }
                        sub_uniq_n = decode.dedupU32ModInto(rids_host[sub_start * tk_usize .. sub_end * tk_usize], emod, models[0].host_uniq_eids);
                        const sub_b: u32 = @intCast(sub_end - sub_start);
                        for (0..w) |r| {
                            const m = models[r];
                            const ws = workspaces[r];
                            const lay = &m.layer_descs[ve.layer_idx];
                            try m.expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..sub_uniq_n], queues[r]);
                            try submitBatchedMoeBody(
                                m,
                                ws,
                                queues[r],
                                kernels[r],
                                lay,
                                sub_b,
                                ws.router_ids_s.va + @as(u64, sub_start * tk_usize) * @sizeOf(u32),
                                ws.ln2_s.va + @as(u64, sub_start * H) * @sizeOf(u16),
                                ws.expert_outs_s.va + @as(u64, sub_start * tk_usize * H) * @sizeOf(u16),
                            );
                        }
                        sub_start = sub_end;
                    }
                    for (0..w) |r| {
                        try submitBatchedMoeWeightedSum(models[r], workspaces[r], queues[r], kernels[r], B);
                    }
                }
            } else {
                for (0..w) |r| {
                    const m = models[r];
                    const ws = workspaces[r];
                    const k = kernels[r];
                    try submitVisitD2ToMoE(m, ws, queues[r], &sigs[r], k, dense_mode, (w > 1), B, v, &n_blocks[r]);
                    try submitBatchedMoeWeightedSum(m, ws, queues[r], k, B);
                }
            }
            if (w > 1) {
                try tp_group.allReduceF32Async(moe_sum_vas[0..w], moe_sum_vas[0..w], B_usize * H, queues[0..w]);
            }
            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const k = kernels[r];
                const lay = &m.layer_descs[ve.layer_idx];
                const sr_k = k.sconv_res_f32 orelse return error.KernelNotLoaded;
                const scr = abi.Hix2BatchedSconvResArgs{
                    .o_out_va = ws.moe_sum_s.va,
                    .attn_state_va = m.pager.mlpStateVaForSeq(v, 0),
                    .conv_w_va = lay.post_mlp_conv_w_va,
                    .hidden_va = ws.hidden_s.va,
                    .residual_va = ws.residual_s.va,
                    .block_states_va = ws.block_states_s.va,
                    .seq_pos_va = ws.seq_pos_s.va,
                    .seq_ids_va = ws.seq_ids_s.va,
                    .m_batch = B,
                    .hidden_size = H,
                    .is_boundary = lay.is_boundary,
                    .n_blocks = n_blocks[r],
                    .block_stride_elems = bs_stride,
                    .pad = 0,
                };
                try m.device.submitKernelEx(queues[r], sr_k, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null, q_pipe);
            }
        }

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const v_loc: u32 = m.vocab_local;

            const far = abi.Hix2PrefillAttnResArgs{
                .block_states_va = ws.block_states_s.va,
                .partial_va = ws.hidden_s.va,
                .query_va = m.final_ar_q_va,
                .norm_w_va = 0,
                .out_f32_va = ws.ar_qkv_s.va,
                .out_f16_va = 0,
                .m_tokens = B,
                .n_blocks = n_blocks[r],
                .num_queries = 1,
                .hidden_size = H,
                .block_stride_elems = bs_stride,
                .tok_stride_elems = H,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null, q_pipe);

            const fn_args = abi.Hix2PrefillFinalNormArgs{
                .in_f32_va = ws.ar_qkv_s.va,
                .norm_w_va = m.final_norm_w_va,
                .out_f16_va = ws.hq_s.va,
                .tap_bf16_va = 0,
                .hidden_size = H,
                .write_tap = 0,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.final_norm_tap, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null, q_pipe);

            const lm_seg = [_]abi.Hix2BatchedDenseSeg{
                .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .w_scale_va = 0, .out_va = ws.logits_s.va, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
            };
            try submitBatchedDenseMulti(m.device, queues[r], k, B, H, 1, &lm_seg, if (need_full_logits and !cap) &sigs[r] else null);

            if (!need_full_logits) {
                if (v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null) {
                    try prefill.submitTwoStageArgmax(
                        m.device,
                        queues[r],
                        k.softcap_argmax_part.?,
                        k.softcap_argmax_final.?,
                        ws.logits_s.va,
                        v_loc,
                        ws.argmax_part_val_s.va,
                        ws.argmax_part_idx_s.va,
                        if (w == 1) ws.out_tok_s.va else ws.argmax_idx_s.va,
                        ws.argmax_val_s.va,
                        v_loc,
                        B_usize,
                        SOFTCAP,
                        if (!cap and w == 1) &sigs[r] else null,
                        .{ .barrier = true, .flush_doorbell = !cap },
                    );
                } else {
                    const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
                    for (0..B_usize) |bi| {
                        const sav = SoftcapArgmaxValArgs{
                            .logits_va = ws.logits_s.va + @as(u64, bi) * v_loc * @sizeOf(f32),
                            .out_val_va = ws.argmax_val_s.va + @as(u64, bi) * @sizeOf(f32),
                            .out_idx_va = (if (w == 1) ws.out_tok_s.va else ws.argmax_idx_s.va) + @as(u64, bi) * @sizeOf(u32),
                            .vocab_size = v_loc,
                            .softcap = SOFTCAP,
                        };
                        try m.device.submitKernelEx(
                            queues[r],
                            sav_k,
                            .{ 1, 1, 1 },
                            .{ 256, 1, 1 },
                            0,
                            std.mem.asBytes(&sav),
                            if (!cap and w == 1 and B_usize == 1) &sigs[r] else null,
                            .{ .barrier = (bi == 0), .flush_doorbell = !cap and ((w == 1 and B_usize == 1) or (w > 1 and bi + 1 == B_usize)) },
                        );
                    }
                    if (!cap and w == 1 and B_usize > 1) {
                        try m.device.submitBarrier(queues[r], &.{}, &sigs[r]);
                    }
                }
            }
        }
        if (cap) {
            if (!need_full_logits and w > 1) {
                try tp_group.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], B_usize, queues[0..w], null);
            }
            for (0..w) |r| {
                try models[r].device.endGraphCapture(queues[r]);
                tp_capturing[r] = false;
                workspaces[r].graph_captures += 1;
            }
        }
    }

    if (use_graphs) {
        if (tp_all_hit) {
            for (0..w) |r| workspaces[r].graph_hits += 1;
        }
        for (0..w) |r| {
            try models[r].device.replayGraph(queues[r], &tp_entries[r].graph, &sigs[r]);
        }
        for (0..w) |r| {
            try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
        }
        if (w > 1) try tp_group.checkAbort();
    }

    if (!need_full_logits) {
        if (!use_graphs) {
            if (w > 1) {
                try tp_group.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], B_usize, queues[0..w], sigs[0..w]);
            } else {
                try models[0].device.waitSignal(queues[0], &sigs[0], 10_000_000_000);
            }
        }
        try models[0].device.copyD2H(std.mem.sliceAsBytes(out_tokens), workspaces[0].arena.buf, workspaces[0].out_tok_s.offset);
    } else {
        if (!use_graphs) {
            for (0..w) |r| {
                try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
            }
            if (w > 1) try tp_group.checkAbort();
        }
        const vocab_sz: usize = models[0].vocab_size;
        const alloc = models[0].allocator;
        const full_logits: []f32 = if (out_logits) |olg| blk: {
            std.debug.assert(olg.len == B_usize * vocab_sz);
            break :blk olg;
        } else blk: {
            if (workspaces[0].host_full_logits == null) {
                workspaces[0].host_full_logits = try alloc.alloc(f32, workspaces[0].max_batch * vocab_sz);
                workspaces[0].host_logits_alloc = alloc;
            }
            break :blk workspaces[0].host_full_logits.?[0 .. B_usize * vocab_sz];
        };

        var all_staged = true;
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            if (ws.tp_logits_stage == null) {
                ws.tp_logits_stage = m.device.allocMem(m.dev_idx, ws.max_batch * m.vocab_local * @sizeOf(f32), .host_pinned) catch null;
            }
            if (ws.tp_logits_stage == null or ws.tp_logits_stage.?.host_ptr == null) {
                all_staged = false;
            }
        }

        if (all_staged) {
            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const n_bytes = B_usize * m.vocab_local * @sizeOf(f32);
                try m.device.submitCopyAsync(queues[r], ws.tp_logits_stage.?.va, ws.logits_s.va, n_bytes, &sigs[r]);
            }
            for (0..w) |r| {
                try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
            }
            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const v_loc: usize = m.vocab_local;
                const s_ptr: [*]const f32 = @ptrCast(@alignCast(ws.tp_logits_stage.?.host_ptr.?));
                for (0..B_usize) |bi| {
                    @memcpy(
                        full_logits[bi * vocab_sz + m.vocab_start ..][0..v_loc],
                        s_ptr[bi * v_loc ..][0..v_loc],
                    );
                }
            }
        } else {
            var max_v_loc: usize = 0;
            for (0..w) |r| max_v_loc = @max(max_v_loc, models[r].vocab_local);
            const shard_buf = try alloc.alloc(f32, B_usize * max_v_loc);
            defer alloc.free(shard_buf);

            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const v_loc: usize = m.vocab_local;
                const n_elems = B_usize * v_loc;
                const s_slice = shard_buf[0..n_elems];
                try m.device.copyD2H(std.mem.sliceAsBytes(s_slice), ws.arena.buf, ws.logits_s.offset);
                for (0..B_usize) |bi| {
                    @memcpy(
                        full_logits[bi * vocab_sz + m.vocab_start ..][0..v_loc],
                        s_slice[bi * v_loc ..][0..v_loc],
                    );
                }
            }
        }
        for (0..B_usize) |bi| {
            const sp = if (sampling_per_slot) |sps| sps[bi] else util.sampling.SamplingParams{};
            out_tokens[bi] = util.sampling.sampleFromLogits(
                full_logits[bi * vocab_sz ..][0..vocab_sz],
                sp,
                SOFTCAP,
                @as(f64, util.sampling.randU01FromSeed(sp.seed, seq_pos[bi])),
            );
        }
    }
    for (models) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    }
}

test "batched decode ABI sizes match C header" {
    try std.testing.expectEqual(@as(usize, 400), @sizeOf(abi.Hix2BatchedDenseMultiArgs));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(abi.Hix2BatchedAttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 176), @sizeOf(abi.Hix2DecodeL3MqSplitArgs));
}
