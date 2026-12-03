const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const ArenaMod = @import("../mem/arena.zig");
const PagerMod = @import("../mem/kv_conv_pager.zig");
const cfg = @import("inkling2_config.zig").Inkling2Config;
const layer0 = @import("inkling2_layer0.zig");
const decode = @import("inkling2_decode.zig");
const prefill = @import("inkling2_prefill.zig");
const p2p_tp = @import("../sched/p2p_tp.zig");

const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const EXPERT_MOD: usize = decode.EXPERT_MOD;
const SOFTCAP: f32 = decode.SOFTCAP;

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
}

const CopyF32Args = extern struct {
    src_va: u64,
    dst_va: u64,
    count: u32,
    pad: u32 = 0,
};

const MoeWeightedSumF32Args = extern struct {
    expert_outs_va: u64,
    router_wts_va: u64,
    out_f32_va: u64,
    m_tokens: u32,
    hidden_size: u32,
    top_k: u32,
    pad: u32 = 0,
};

const SoftcapArgmaxValArgs = extern struct {
    logits_va: u64,
    out_val_va: u64,
    out_idx_va: u64,
    vocab_size: u32,
    softcap: f32,
};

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
};

pub fn loadBatchedDecodeKernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    p3_k: prefill.Phase3Kernels,
) !BatchedDecodeKernels {
    var path_buf: [512]u8 = undefined;
    const bat_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_batched_decode.hsaco", .{hsaco_dir});
    const bat_elf = try std.Io.Dir.cwd().readFileAlloc(io, bat_path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(bat_elf);
    const bat_mod = try device.loadHsaco(dev_idx, bat_elf);

    return .{
        .dense_multi = try device.getKernel(bat_mod, "hix2_batched_dense_multi"),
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
        .softcap_argmax = try device.getKernel(bat_mod, "hix2_batched_softcap_argmax"),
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
    };
}

pub const BatchedDecodeWorkspace = struct {
    arena: ArenaMod.VramArena,
    max_batch: usize,
    max_splits: u32,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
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
    logits_s: ArenaMod.VramSlice,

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

        const exact_bytes: usize =
            lm_B * @sizeOf(u32) * 4 +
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

        return .{
            .arena = arena,
            .max_batch = B,
            .max_splits = @intCast(max_splits),
            .max_tiles_w13 = mt_w13,
            .max_tiles_w2 = mt_w2,
            .tokens_s = try arena.alloc(B * @sizeOf(u32), 64),
            .seq_pos_s = try arena.alloc(B * @sizeOf(u32), 64),
            .seq_ids_s = try arena.alloc(B * @sizeOf(u32), 64),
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
            .logits_s = try arena.alloc(lm_B * v_size * @sizeOf(f32), 64),
        };
    }

    pub fn deinit(self: *BatchedDecodeWorkspace, device: hal.DeviceHAL) void {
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
    try device.submitKernel(q, k.dense_multi, .{ total_tiles, batch_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), sig);
}

pub fn runBatchedDecodeStep(
    m: *const decode.MegaModel,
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
    m: *const decode.MegaModel,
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
        const cp = CopyF32Args{ .src_va = ws.hidden_s.va, .dst_va = ws.pre_hidden_s.va, .count = B * H };
        try m.device.submitKernel(q, k.copy_f32, .{ (cp.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp), null);
    }
    if (ve.has_msgs and ve.layer_idx == cfg.loop_start) {
        n_prev.* = if (n_blocks.* > n_pre.* + 1) (n_blocks.* - n_pre.* - 1) else 0;
        const cp_prev = CopyF32Args{ .src_va = ws.hidden_s.va, .dst_va = ws.prev_hidden_s.va, .count = B * H };
        try m.device.submitKernel(q, k.copy_f32, .{ (cp_prev.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_prev), null);

        for (0..n_prev.*) |b_i| {
            const b_off = @as(u64, n_pre.* + 1 + @as(u32, @intCast(b_i))) * bs_stride * @sizeOf(f32);
            const d_off = @as(u64, b_i) * bs_stride * @sizeOf(f32);
            const cp_b = CopyF32Args{ .src_va = ws.block_states_s.va + b_off, .dst_va = ws.prev_blocks_s.va + d_off, .count = B * H };
            try m.device.submitKernel(q, k.copy_f32, .{ (cp_b.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_b), null);
        }

        const cp_hid = CopyF32Args{ .src_va = ws.pre_hidden_s.va, .dst_va = ws.hidden_s.va, .count = B * H };
        try m.device.submitKernel(q, k.copy_f32, .{ (cp_hid.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_hid), null);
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
        try m.device.submitKernel(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar), null);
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
        try m.device.submitKernel(q, k.final_norm_tap, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&l0n), null);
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
        try m.device.submitKernel(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&aar), null);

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
            try m.device.submitKernel(q, k.msg_gate_prep, .{ B, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep), null);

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
            try m.device.submitKernel(q, k.msg_gate_mix_norm, .{ B, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix), null);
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
        try submitBatchedDenseMulti(m.device, q, k, B, H, 0, &dyn_segs, null);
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
    try m.device.submitKernel(q, k.kv_prep_paged, .{ nkv, B, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null);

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
        try m.device.submitKernel(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null);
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
        try m.device.submitKernel(q, k.rel_attn_split, .{ nh, max_splits_launch, B }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp_args), null);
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
    try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, B, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd_args), null);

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

fn submitVisitD2ToMoE(
    m: *const decode.MegaModel,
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
    const inter: u32 = m.inter_local;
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
    try m.device.submitKernel(q, d2_k, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null);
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
    try m.device.submitKernel(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar_d3), null);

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
        try m.device.submitKernel(q, k.msg_gate_prep, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep_m), null);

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
        try m.device.submitKernel(q, k.msg_gate_mix_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix_m), null);
    }

    // Stage D4 + E: Router + Zero-Sync Grouped HI2 MoE
    const emod = lay.expert_mod;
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
    try m.device.submitKernel(q, k.moe_router_topk8_prefill, .{ B, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr), null);

    const pairs: u32 = B * top_k;
    const grp_a = abi.Hix2BatchedMoeGroupArgs{
        .router_ids_va = ws.router_ids_s.va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .m_batch = B,
        .top_k = top_k,
        .expert_mod = emod,
        .pad = 0,
    };
    try m.device.submitKernel(q, k.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null);

    const fw1 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ws.ln2_s.va,
        .experts_desc_va = lay.experts_w13_va,
        .router_ids_va = ws.router_ids_s.va,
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
    try m.device.submitKernel(q, k.moe_fwht_scale, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null);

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
    try m.device.submitKernel(q, k.hi2_moe, .{ ws.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1), null);
    if (lay.experts_w3_va != 0) {
        var hm1_w3 = hm1;
        hm1_w3.experts_desc_va = lay.experts_w3_va;
        try m.device.submitKernel(q, k.hi2_moe, .{ ws.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1_w3), null);
    }

    const fw2 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ws.gu_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .router_ids_va = ws.router_ids_s.va,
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
    try m.device.submitKernel(q, k.moe_fwht_scale, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null);

    const hm2 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = ws.x_rot_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .out_f16_va = ws.expert_outs_s.va,
        .out_stride = H,
        .max_row_tiles = ws.max_tiles_w2,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernel(q, k.hi2_moe, .{ ws.max_tiles_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm2), null);
}

fn softcapVal(raw: f32) f32 {
    if (SOFTCAP <= 0.0) return raw;
    return @floatCast(std.math.tanh(@as(f64, raw) / @as(f64, SOFTCAP)) * @as(f64, SOFTCAP));
}

fn sampleLogitsHostRow(logits: []const f32, sp: prefill.SamplingParams, step_pos: u32) u32 {
    const n = logits.len;
    var g_max: f32 = -1.0e30;
    var g_min: f32 = 1.0e30;
    var argmax_i: u32 = 0;
    for (logits, 0..) |raw, idx| {
        const v = softcapVal(raw);
        if (v > g_max) {
            g_max = v;
            argmax_i = @intCast(idx);
        }
        if (v < g_min) g_min = v;
    }
    if (sp.temperature <= 0.0) return argmax_i;

    var l_thr: f32 = g_min;
    if (sp.top_k > 0 and sp.top_k < n) {
        var lo: f32 = g_min;
        var hi: f32 = g_max;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var cnt: usize = 0;
            for (logits) |raw| {
                if (softcapVal(raw) >= mid) cnt += 1;
            }
            if (cnt >= sp.top_k) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        l_thr = lo;
    }

    const inv_t: f64 = 1.0 / @as(f64, sp.temperature);
    const g_max_64: f64 = g_max;
    var tot_k: f64 = 0.0;
    for (logits) |raw| {
        const v = softcapVal(raw);
        if (v >= l_thr) {
            tot_k += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }

    if (sp.top_p > 0.0 and sp.top_p < 1.0 and tot_k > 0.0) {
        var lo: f32 = l_thr;
        var hi: f32 = g_max;
        const target_sum: f64 = @as(f64, sp.top_p) * tot_k;
        for (0..24) |_| {
            const mid = 0.5 * (lo + hi);
            var partial: f64 = 0.0;
            for (logits) |raw| {
                const v = softcapVal(raw);
                if (v >= mid) {
                    partial += @exp((@as(f64, v) - g_max_64) * inv_t);
                }
            }
            if (partial >= target_sum) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        l_thr = lo;
    }

    var tot_f: f64 = 0.0;
    for (logits) |raw| {
        const v = softcapVal(raw);
        if (v >= l_thr) {
            tot_f += @exp((@as(f64, v) - g_max_64) * inv_t);
        }
    }
    if (!(tot_f > 0.0)) return argmax_i;

    const u: f64 = prefill.randU01FromSeed(sp.seed, step_pos);
    const tgt: f64 = u * tot_f;
    var cdf: f64 = 0.0;
    var picked: u32 = argmax_i;
    for (logits, 0..) |raw, idx| {
        const v = softcapVal(raw);
        if (v >= l_thr) {
            cdf += @exp((@as(f64, v) - g_max_64) * inv_t);
            picked = @intCast(idx);
            if (cdf >= tgt) break;
        }
    }
    return picked;
}

pub fn runBatchedDecodeStepWithSampling(
    m: *const decode.MegaModel,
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

    const B: u32 = @intCast(B_usize);
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const bs_stride: u32 = @intCast(ws.max_batch * H);
    const h_grid: u32 = (H + 255) / 256;

    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));
    try m.device.copyH2D(ws.arena.buf, ws.seq_pos_s.offset, std.mem.sliceAsBytes(seq_pos));
    try m.device.copyH2D(ws.arena.buf, ws.seq_ids_s.offset, std.mem.sliceAsBytes(seq_ids));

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
    try m.device.submitKernel(q, k.embed_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null);

    var n_blocks: u32 = 0;
    var n_pre: u32 = 0;
    var n_prev: u32 = 0;

    for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
        const lay = &m.layer_descs[ve.layer_idx];

        try submitVisitPreD1(m, ws, q, k, kv_mode, dense_mode, false, B, seq_pos, shared_prefix_tokens, v, &n_blocks, &n_pre, &n_prev);
        try submitVisitD2ToMoE(m, ws, q, k, dense_mode, false, B, v, &n_blocks);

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
        try m.device.submitKernel(q, k.moe_accum_sconv_res, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&macc), null);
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
    try m.device.submitKernel(q, k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null);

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
    try m.device.submitKernel(q, k.final_norm_tap, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);

    const v_size: u32 = m.vocab_local;
    const lm_seg = [_]abi.Hix2BatchedDenseSeg{
        .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .w_scale_va = 0, .out_va = ws.logits_s.va, .n_rows = v_size, .ldx = H, .ldo = v_size, .out_f32 = 1 },
    };
    try submitBatchedDenseMulti(m.device, q, k, B, H, 1, &lm_seg, null);

    var any_stochastic = false;
    if (sampling_per_slot) |sps| {
        for (sps) |sp| {
            if (sp.temperature > 0.0) {
                any_stochastic = true;
                break;
            }
        }
    }
    if (!any_stochastic) {
        const sc_args = abi.Hix2BatchedSoftcapArgmaxArgs{
            .logits_va = ws.logits_s.va,
            .out_tok_va = ws.out_tok_s.va,
            .m_batch = B,
            .vocab_size = v_size,
            .softcap = SOFTCAP,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.softcap_argmax, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), sig);
    } else {
        const sps = sampling_per_slot.?;
        const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
        for (sps, 0..) |sp, bi| {
            const end_sig: ?*hal.Signal = if (bi + 1 == B_usize) sig else null;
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
                try m.device.submitKernel(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig);
            } else {
                const sc_args = abi.Hix2BatchedSoftcapArgmaxArgs{
                    .logits_va = l_va,
                    .out_tok_va = o_va,
                    .m_batch = 1,
                    .vocab_size = v_size,
                    .softcap = SOFTCAP,
                    .pad = 0,
                };
                try m.device.submitKernel(q, k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig);
            }
        }
    }
    try m.device.waitSignal(q, sig, 10_000_000_000);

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

    const B: u32 = @intCast(B_usize);
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const bs_stride: u32 = @intCast(workspaces[0].max_batch * H);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (B + 31) / 32;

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
        const k = kernels[r];
        moe_sum_vas[r] = ws.moe_sum_s.va;
        val_vas[r] = ws.argmax_val_s.va;
        idx_vas[r] = ws.argmax_idx_s.va;
        out_tok_vas[r] = ws.out_tok_s.va;
        vocab_offsets[r] = m.vocab_start;

        try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));
        try m.device.copyH2D(ws.arena.buf, ws.seq_pos_s.offset, std.mem.sliceAsBytes(seq_pos));
        try m.device.copyH2D(ws.arena.buf, ws.seq_ids_s.offset, std.mem.sliceAsBytes(seq_ids));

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
        try m.device.submitKernel(queues[r], k.embed_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null);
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
            try tp_group.allReduceF32(moe_sum_vas[0..w], moe_sum_vas[0..w], B_usize * H, queues[0..w], sigs[0..w]);
        }
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            try submitVisitD2ToMoE(m, ws, queues[r], k, dense_mode, (w > 1), B, v, &n_blocks[r]);
            const mws_k = k.moe_weighted_sum_f32 orelse return error.KernelNotLoaded;
            const mw = MoeWeightedSumF32Args{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .out_f32_va = ws.moe_sum_s.va,
                .m_tokens = B,
                .hidden_size = H,
                .top_k = top_k,
            };
            try m.device.submitKernel(queues[r], mws_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null);
        }
        if (w > 1) {
            try tp_group.allReduceF32(moe_sum_vas[0..w], moe_sum_vas[0..w], B_usize * H, queues[0..w], sigs[0..w]);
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
            try m.device.submitKernel(queues[r], sr_k, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null);
        }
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
        try m.device.submitKernel(queues[r], k.attn_res, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null);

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
        try m.device.submitKernel(queues[r], k.final_norm_tap, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);

        const lm_seg = [_]abi.Hix2BatchedDenseSeg{
            .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .w_scale_va = 0, .out_va = ws.logits_s.va, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
        };
        try submitBatchedDenseMulti(m.device, queues[r], k, B, H, 1, &lm_seg, if (need_full_logits) &sigs[r] else null);

        if (!need_full_logits) {
            const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
            for (0..B_usize) |bi| {
                const sav = SoftcapArgmaxValArgs{
                    .logits_va = ws.logits_s.va + @as(u64, bi) * v_loc * @sizeOf(f32),
                    .out_val_va = ws.argmax_val_s.va + @as(u64, bi) * @sizeOf(f32),
                    .out_idx_va = (if (w == 1) ws.out_tok_s.va else ws.argmax_idx_s.va) + @as(u64, bi) * @sizeOf(u32),
                    .vocab_size = v_loc,
                    .softcap = SOFTCAP,
                };
                try m.device.submitKernel(queues[r], sav_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), if (w == 1 and bi + 1 == B_usize) &sigs[r] else null);
            }
        }
    }

    if (!need_full_logits) {
        if (w > 1) {
            try tp_group.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], B_usize, queues[0..w], sigs[0..w]);
        } else {
            try models[0].device.waitSignal(queues[0], &sigs[0], 10_000_000_000);
        }
        try models[0].device.copyD2H(std.mem.sliceAsBytes(out_tokens), workspaces[0].arena.buf, workspaces[0].out_tok_s.offset);
    } else {
        for (0..w) |r| {
            try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
        }
        const alloc = models[0].allocator;
        var owned_full: ?[]f32 = null;
        defer if (owned_full) |buf| alloc.free(buf);
        const full_logits: []f32 = if (out_logits) |olg| blk: {
            std.debug.assert(olg.len == B_usize * VOCAB_SIZE);
            break :blk olg;
        } else blk: {
            const buf = try alloc.alloc(f32, B_usize * VOCAB_SIZE);
            owned_full = buf;
            break :blk buf;
        };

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
                    full_logits[bi * VOCAB_SIZE + m.vocab_start ..][0..v_loc],
                    s_slice[bi * v_loc ..][0..v_loc],
                );
            }
        }
        for (0..B_usize) |bi| {
            const sp = if (sampling_per_slot) |sps| sps[bi] else prefill.SamplingParams{};
            out_tokens[bi] = sampleLogitsHostRow(full_logits[bi * VOCAB_SIZE ..][0..VOCAB_SIZE], sp, seq_pos[bi]);
        }
    }
}

fn seedAndPrepareMultiSeq(m: *decode.MegaModel, kv_mode: PagerMod.KvCacheMode, pos0: []const u32) !void {
    try m.resetAllSeqsForKvMode(kv_mode);
    for (pos0, 0..) |p0, sid| {
        try m.pager.ensureRangeAllVisits(sid, 0, p0 + 32);
    }
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try decode.seedKvPoolsBounded(m, kv_mode);
    try m.resetConvAndBarriers();
}

fn testBatchedSoloVsConcurrentParity(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    out: anytype,
) !void {
    const N: usize = 8;
    const STEPS: usize = 4;
    const pos0 = [N]u32{ 1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288 };
    var tok0: [N]u32 = undefined;
    for (0..N) |i| tok0[i] = @intCast(42 + i * 17);

    const ModeCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const cfgs = [_]ModeCfg{
        .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
        .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
    };

    const solo_logits = try m.allocator.alloc(f32, N * STEPS * VOCAB_SIZE);
    defer m.allocator.free(solo_logits);
    const conc_logits = try m.allocator.alloc(f32, N * VOCAB_SIZE);
    defer m.allocator.free(conc_logits);
    const mega_logits = try m.allocator.alloc(f32, VOCAB_SIZE);
    defer m.allocator.free(mega_logits);

    for (cfgs) |mc| {
        var solo_toks: [N][STEPS]u32 = undefined;
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);

        // 1. Solo reference (`c=1` per sequence)
        for (0..N) |sid| {
            var cur_tok = [_]u32{tok0[sid]};
            var out_t = [_]u32{0};
            const sid_arr = [_]u32{@intCast(sid)};
            for (0..STEPS) |st| {
                const sp = [_]u32{pos0[sid] + @as(u32, @intCast(st))};
                const lg_slice = solo_logits[(sid * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE];
                try runBatchedDecodeStep(m, ws, q, sig, k, mc.kv_mode, mc.dense_mode, &cur_tok, &sp, &sid_arr, &out_t, lg_slice);
                solo_toks[sid][st] = out_t[0];
                cur_tok[0] = out_t[0];
            }
        }

        // 2. Concurrent `c=4` (two batches: {0..3} and {4..7})
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);
        for (0..2) |grp_i| {
            const base = grp_i * 4;
            var cur_toks: [4]u32 = undefined;
            var cur_sids: [4]u32 = undefined;
            var out_t: [4]u32 = undefined;
            for (0..4) |j| {
                cur_toks[j] = tok0[base + j];
                cur_sids[j] = @intCast(base + j);
            }
            for (0..STEPS) |st| {
                var sp: [4]u32 = undefined;
                for (0..4) |j| sp[j] = pos0[base + j] + @as(u32, @intCast(st));
                try runBatchedDecodeStep(m, ws, q, sig, k, mc.kv_mode, mc.dense_mode, &cur_toks, &sp, &cur_sids, &out_t, conc_logits[0 .. 4 * VOCAB_SIZE]);
                for (0..4) |j| {
                    const sid = base + j;
                    const ref_lg = solo_logits[(sid * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE];
                    const got_lg = conc_logits[j * VOCAB_SIZE ..][0..VOCAB_SIZE];
                    if (out_t[j] != solo_toks[sid][st] or !std.mem.eql(u8, std.mem.sliceAsBytes(got_lg), std.mem.sliceAsBytes(ref_lg))) {
                        const st_cmp = layer0.compareF32(got_lg, ref_lg);
                        try out.print("FAIL solo_vs_c4 ({s}, sid={d}, step={d}): got_tok={d} solo_tok={d} rel_l2={e:.3} max_abs={e:.3}\n", .{
                            mc.label, sid, st, out_t[j], solo_toks[sid][st], st_cmp.rel_l2, st_cmp.max_abs,
                        });
                        try out.flush();
                        return error.VerificationFailed;
                    }
                    cur_toks[j] = out_t[j];
                }
            }
        }
        try out.print("[PASS] batched_solo_vs_c4 ({s}, 8 seqs x 4 steps): 0 differing tokens, 0 differing logit bytes\n", .{mc.label});
        try out.flush();

        // 3. Concurrent `c=8` (single batch {0..7})
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);
        var cur8: [8]u32 = tok0;
        var sids8 = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var out8: [8]u32 = undefined;
        for (0..STEPS) |st| {
            var sp8: [8]u32 = undefined;
            for (0..8) |j| sp8[j] = pos0[j] + @as(u32, @intCast(st));
            try runBatchedDecodeStep(m, ws, q, sig, k, mc.kv_mode, mc.dense_mode, &cur8, &sp8, &sids8, &out8, conc_logits[0 .. 8 * VOCAB_SIZE]);
            for (0..8) |sid| {
                const ref_lg = solo_logits[(sid * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE];
                const got_lg = conc_logits[sid * VOCAB_SIZE ..][0..VOCAB_SIZE];
                if (out8[sid] != solo_toks[sid][st] or !std.mem.eql(u8, std.mem.sliceAsBytes(got_lg), std.mem.sliceAsBytes(ref_lg))) {
                    const st_cmp = layer0.compareF32(got_lg, ref_lg);
                    try out.print("FAIL solo_vs_c8 ({s}, sid={d}, step={d}): got_tok={d} solo_tok={d} rel_l2={e:.3} max_abs={e:.3}\n", .{
                        mc.label, sid, st, out8[sid], solo_toks[sid][st], st_cmp.rel_l2, st_cmp.max_abs,
                    });
                    try out.flush();
                    return error.VerificationFailed;
                }
                cur8[sid] = out8[sid];
            }
        }
        try out.print("[PASS] batched_solo_vs_c8 ({s}, 8 seqs x 4 steps): 0 differing tokens, 0 differing logit bytes\n", .{mc.label});
        try out.flush();

        // 4. Cross-check seq 0 (pos=1024, 4 steps) against persistent `c=1` `hix2_decode_megakernel`
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);
        const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));
        const launch_args = abi.Hix2MegaLaunchArgs{ .state_va = m.state_slice.va };
        @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
        var next_seq: u64 = 1;
        var active = true;
        try m.device.submitKernel(q, k.decode_megakernel, .{ abi.HIX2_MEGA_CTAS, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&launch_args), sig);
        defer if (active) decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

        var m_tok: u32 = tok0[0];
        var min_cos: f64 = 1.0;
        for (0..STEPS) |st| {
            pkt.seq_pos = pos0[0] + @as(u32, @intCast(st));
            pkt.token_id = m_tok;
            pkt.kv_mode = @intFromEnum(mc.kv_mode);
            pkt.dense_mode = mc.dense_mode;
            pkt.num_visits = abi.HIX2_NUM_VISITS;
            pkt.vocab_size = VOCAB_SIZE;
            pkt.capture_taps = 0;
            pkt.softcap = SOFTCAP;
            pkt.out_logits_va = m.out_logits_host_buf.va;
            pkt.taps_bf16_va = 0;
            @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);
            const db = next_seq;
            next_seq += 1;
            decode.writeRingDoorbell(pkt, db);
            try decode.pollRingComplete(pkt, db, 10_000_000_000);
            m_tok = pkt.out_token_id;
            asm volatile ("lfence" ::: .{ .memory = true });
            @memcpy(std.mem.sliceAsBytes(mega_logits), m.out_logits_host_buf.host_ptr.?[0 .. VOCAB_SIZE * @sizeOf(f32)]);
            const cs = decode.cosineSimilarityF32(solo_logits[(0 * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE], mega_logits);
            if (cs < min_cos) min_cos = cs;
            if (m_tok != solo_toks[0][st]) {
                try out.print("FAIL batched_vs_megakernel ({s}, step={d}): batched={d} mega={d} cos={d:.6}\n", .{
                    mc.label, st, solo_toks[0][st], m_tok, cs,
                });
                try out.flush();
                return error.VerificationFailed;
            }
        }
        decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
        active = false;
        const cos_floor: f64 = if (mc.dense_mode == abi.HIX2_DENSE_MODE_FP16) 0.9999 else 0.9985;
        if (min_cos < cos_floor) {
            try out.print("FAIL batched_vs_megakernel ({s}): min_cos={d:.6} < {d:.4}\n", .{ mc.label, min_cos, cos_floor });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] batched_vs_megakernel ({s}, pos=1024, 4 steps): 4/4 exact tok match, min_cos={d:.6}\n", .{ mc.label, min_cos });
        try out.flush();
    }
}

fn benchConcurrencyScaling(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    out: anytype,
) !void {
    const ModeCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const cfgs = [_]ModeCfg{
        .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
    };
    const ctx_levels = [_]u32{ 2048, 16384 };
    const batches = [_]usize{ 1, 2, 4, 8 };
    const n_warmup: usize = 2;
    const n_iters: usize = 10;

    for (cfgs) |mc| {
        var ctx_init: [8]u32 = undefined;
        for (&ctx_init) |*p| p.* = 16384;
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &ctx_init);

        for (ctx_levels) |clen| {
            // 1. Persistent `c=1` megakernel baseline
            try m.resetConvAndBarriers();
            const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));
            const launch_args = abi.Hix2MegaLaunchArgs{ .state_va = m.state_slice.va };
            @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
            var next_seq: u64 = 1;
            var active = true;
            try m.device.submitKernel(q, k.decode_megakernel, .{ abi.HIX2_MEGA_CTAS, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&launch_args), sig);
            defer if (active) decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

            var mega_ns: [n_iters]i64 = undefined;
            var mtok: u32 = 42;
            for (0..(n_warmup + n_iters)) |it| {
                pkt.seq_pos = clen + @as(u32, @intCast(it));
                pkt.token_id = mtok;
                pkt.kv_mode = @intFromEnum(mc.kv_mode);
                pkt.dense_mode = mc.dense_mode;
                pkt.num_visits = abi.HIX2_NUM_VISITS;
                pkt.vocab_size = VOCAB_SIZE;
                pkt.capture_taps = 0;
                pkt.softcap = SOFTCAP;
                pkt.out_logits_va = m.out_logits_slice.va;
                pkt.taps_bf16_va = 0;
                @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);
                const db = next_seq;
                next_seq += 1;
                const t0 = decode.nowNs();
                decode.writeRingDoorbell(pkt, db);
                try decode.pollRingComplete(pkt, db, 10_000_000_000);
                const dt: i64 = @intCast(decode.nowNs() - t0);
                mtok = pkt.out_token_id;
                if (it >= n_warmup) mega_ns[it - n_warmup] = dt;
            }
            decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
            active = false;
            std.mem.sort(i64, &mega_ns, {}, std.sort.asc(i64));
            const mega_min_ms = @as(f64, @floatFromInt(mega_ns[0])) / 1.0e6;
            const mega_p50_ms = @as(f64, @floatFromInt(mega_ns[n_iters / 2])) / 1.0e6;
            const mega_p99_ms = @as(f64, @floatFromInt(mega_ns[n_iters - 1])) / 1.0e6;
            const mega_tok_s = 1000.0 / mega_p50_ms;
            try out.print("[CONTRACT_CONC] mode={s} ctx={d} c=1 path=mega min_ms={d:.2} p50_ms={d:.2} p99_ms={d:.2} agg_tok_s={d:.2} per_seq_tok_s={d:.2}\n", .{
                mc.label, clen, mega_min_ms, mega_p50_ms, mega_p99_ms, mega_tok_s, mega_tok_s,
            });
            try out.flush();

            // 2. Batched `c = 1, 2, 4, 8`
            var agg_by_c: [4]f64 = undefined;
            for (batches, 0..) |c_val, bi| {
                try m.resetConvAndBarriers();
                var cur_toks: [8]u32 = undefined;
                var sids: [8]u32 = undefined;
                var sp: [8]u32 = undefined;
                var out_t: [8]u32 = undefined;
                for (0..c_val) |j| {
                    cur_toks[j] = @intCast(42 + j * 17);
                    sids[j] = @intCast(j);
                }
                var b_ns: [n_iters]i64 = undefined;
                for (0..(n_warmup + n_iters)) |it| {
                    for (0..c_val) |j| sp[j] = clen + @as(u32, @intCast(it));
                    const t0 = decode.nowNs();
                    try runBatchedDecodeStep(
                        m,
                        ws,
                        q,
                        sig,
                        k,
                        mc.kv_mode,
                        mc.dense_mode,
                        cur_toks[0..c_val],
                        sp[0..c_val],
                        sids[0..c_val],
                        out_t[0..c_val],
                        null,
                    );
                    const dt: i64 = @intCast(decode.nowNs() - t0);
                    for (0..c_val) |j| cur_toks[j] = out_t[j];
                    if (it >= n_warmup) b_ns[it - n_warmup] = dt;
                }
                std.mem.sort(i64, &b_ns, {}, std.sort.asc(i64));
                const min_ms = @as(f64, @floatFromInt(b_ns[0])) / 1.0e6;
                const p50_ms = @as(f64, @floatFromInt(b_ns[n_iters / 2])) / 1.0e6;
                const p99_ms = @as(f64, @floatFromInt(b_ns[n_iters - 1])) / 1.0e6;
                const per_seq = 1000.0 / p50_ms;
                const agg = @as(f64, @floatFromInt(c_val)) * per_seq;
                agg_by_c[bi] = agg;
                try out.print("[CONTRACT_CONC] mode={s} ctx={d} c={d} path=batched min_ms={d:.2} p50_ms={d:.2} p99_ms={d:.2} agg_tok_s={d:.2} per_seq_tok_s={d:.2}\n", .{
                    mc.label, clen, c_val, min_ms, p50_ms, p99_ms, agg, per_seq,
                });
                try out.flush();
            }

            if (!(agg_by_c[3] > agg_by_c[2] and agg_by_c[2] > agg_by_c[1] and agg_by_c[1] > agg_by_c[0] and agg_by_c[3] > mega_tok_s)) {
                try out.print("FAIL concurrency scaling ({s}, ctx={d}): c1_mega={d:.2} c1_bat={d:.2} c2={d:.2} c4={d:.2} c8={d:.2}\n", .{
                    mc.label, clen, mega_tok_s, agg_by_c[0], agg_by_c[1], agg_by_c[2], agg_by_c[3],
                });
                try out.flush();
                return error.NoSpeedup;
            }
            if (!(agg_by_c[1] > mega_tok_s)) {
                try out.print("[WARN] batched c=2 ({d:.2} tok/s) <= c=1 persistent megakernel ({d:.2} tok/s) at {s} ctx={d}; c=4 ({d:.2}) & c=8 ({d:.2}) scale positively\n", .{
                    agg_by_c[1], mega_tok_s, mc.label, clen, agg_by_c[2], agg_by_c[3],
                });
                try out.flush();
            }
        }
    }
}

pub fn runConcurrencySuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    _ = io;
    {
        var model = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, 8, 8 * 1032, 16512);
        defer model.deinit();

        var ws = try BatchedDecodeWorkspace.init(device, mem_kind, &model);
        defer ws.deinit(device);

        try testBatchedSoloVsConcurrentParity(&model, &ws, q, sig, k, out);
        try benchConcurrencyScaling(&model, &ws, q, sig, k, out);
    }

    // Verify 2D-tiled wide-batch (`c=12` in a single pass, exceeding native 8-seq tile width)
    {
        const N: usize = 12;
        var model12 = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, N, N * 16, 256);
        defer model12.deinit();
        var ws12 = try BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &model12, N);
        defer ws12.deinit(device);

        var pos0: [N]u32 = undefined;
        var toks: [N]u32 = undefined;
        var sids: [N]u32 = undefined;
        for (0..N) |i| {
            pos0[i] = @intCast(64 + i * 8);
            toks[i] = @intCast(100 + i * 13);
            sids[i] = @intCast(i);
        }
        try seedAndPrepareMultiSeq(&model12, .fp16, &pos0);
        const solo_lg = try allocator.alloc(f32, N * VOCAB_SIZE);
        defer allocator.free(solo_lg);
        var solo_t: [N]u32 = undefined;
        for (0..N) |i| {
            var out1 = [_]u32{0};
            try runBatchedDecodeStep(&model12, &ws12, q, sig, k, .fp16, abi.HIX2_DENSE_MODE_W8A16, toks[i .. i + 1], pos0[i .. i + 1], sids[i .. i + 1], &out1, solo_lg[i * VOCAB_SIZE ..][0..VOCAB_SIZE]);
            solo_t[i] = out1[0];
        }

        try seedAndPrepareMultiSeq(&model12, .fp16, &pos0);
        const bat_lg = try allocator.alloc(f32, N * VOCAB_SIZE);
        defer allocator.free(bat_lg);
        var bat_t: [N]u32 = undefined;
        try runBatchedDecodeStep(&model12, &ws12, q, sig, k, .fp16, abi.HIX2_DENSE_MODE_W8A16, &toks, &pos0, &sids, &bat_t, bat_lg);
        for (0..N) |i| {
            const ref = solo_lg[i * VOCAB_SIZE ..][0..VOCAB_SIZE];
            const got = bat_lg[i * VOCAB_SIZE ..][0..VOCAB_SIZE];
            if (bat_t[i] != solo_t[i] or !std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(ref))) {
                const cmp = layer0.compareF32(got, ref);
                try out.print("FAIL batched_wide_c12 (sid={d}): got={d} solo={d} rel_l2={e:.3}\n", .{ i, bat_t[i], solo_t[i], cmp.rel_l2 });
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] batched_wide_c12 (w8a16_fp16kv, c=12 single pass): 0 differing tokens, 0 differing logit bytes\n", .{});
        try out.flush();
    }
}

fn setupSharedPrefix128kPager(
    m: *decode.MegaModel,
    kv_mode: PagerMod.KvCacheMode,
    prefix_len: usize,
    extra_tail: usize,
    num_seqs: usize,
) !void {
    try m.resetAllSeqsForKvMode(kv_mode);
    try decode.seedKvPoolsBounded(m, kv_mode);
    // Allocate sequence 0's full-attention + SWA slots over [0 .. prefix_len + extra_tail)
    try m.pager.ensureRangeAllVisits(0, 0, prefix_len + extra_tail);
    for (1..num_seqs) |sid| {
        try m.pager.sharePrefixBlocks(0, sid, prefix_len);
        // Allocate SWA + any tail full-attention blocks for each concurrent sequence
        const swa_start = if (prefix_len > 1024) prefix_len - 1024 else 0;
        for (0..PagerMod.NUM_VISITS) |v| {
            if (PagerMod.VISIT_TABLE[v].is_sliding) {
                for (swa_start .. prefix_len + extra_tail) |p| {
                    _ = try m.pager.ensureSlot(sid, v, p);
                }
            } else {
                for (prefix_len .. prefix_len + extra_tail) |p| {
                    _ = try m.pager.ensureSlot(sid, v, p);
                }
            }
        }
    }
    try m.pager.syncTablesToDevice(m.device, &m.arena);
}

fn verifyAndBenchAttnPair(
    allocator: std.mem.Allocator,
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    m_queries: u32,
    ctx_len: u32,
    shared_prefix: u32,
    is_dspark: bool,
    verify_parity: bool,
    out: anytype,
    tag: []const u8,
) !void {
    const visit_idx: usize = 5; // full-attention visit
    const ve = PagerMod.VISIT_TABLE[visit_idx];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = &m.visit_descs[visit_idx];
    const max_l_blocks: u32 = @intCast(m.pager.maxLogicalBlocksForVisit(visit_idx));
    const nh: u32 = cfg.num_attention_heads;
    const nkv: u32 = cfg.num_key_value_heads;
    const D: u32 = cfg.head_dim;
    const q_ch: usize = nh * D;

    var sp_buf: [8]u32 = undefined;
    var sid_buf: [8]u32 = undefined;
    for (0..m_queries) |bi| {
        if (is_dspark) {
            sp_buf[bi] = ctx_len + @as(u32, @intCast(bi));
            sid_buf[bi] = 0;
        } else {
            sp_buf[bi] = ctx_len - 1;
            sid_buf[bi] = @intCast(bi);
        }
    }
    try m.device.copyH2D(ws.arena.buf, ws.seq_pos_s.offset, std.mem.sliceAsBytes(sp_buf[0..m_queries]));
    try m.device.copyH2D(ws.arena.buf, ws.seq_ids_s.offset, std.mem.sliceAsBytes(sid_buf[0..m_queries]));

    // Seed deterministic q_raw, rel_raw, sinks, gate_raw in workspace
    const n_q = @as(usize, m_queries) * q_ch;
    const n_r = @as(usize, m_queries) * nh * cfg.d_rel;
    const n_s = @as(usize, m_queries) * nh;
    const q_host = try allocator.alloc(u16, n_q);
    defer allocator.free(q_host);
    const g_host = try allocator.alloc(u16, n_q);
    defer allocator.free(g_host);
    const r_host = try allocator.alloc(u16, n_r);
    defer allocator.free(r_host);
    const s_host = try allocator.alloc(f32, n_s);
    defer allocator.free(s_host);

    for (0..n_q) |i| {
        const f0: f16 = @floatCast(@as(f64, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 41)) - 20)) * 0.03);
        const f1: f16 = @floatCast(@as(f64, @floatFromInt(@as(i32, @intCast((i * 13 + 7) % 37)) - 18)) * 0.04);
        q_host[i] = @bitCast(f0);
        g_host[i] = @bitCast(f1);
    }
    for (0..n_r) |i| {
        const fr: f16 = @floatCast(@as(f64, @floatFromInt(@as(i32, @intCast((i * 11 + 5) % 31)) - 15)) * 0.05);
        r_host[i] = @bitCast(fr);
    }
    for (0..n_s) |i| s_host[i] = -1.5 + @as(f32, @floatFromInt(i % 7)) * 0.25;

    try m.device.copyH2D(ws.arena.buf, ws.q_raw_s.offset, std.mem.sliceAsBytes(q_host));
    try m.device.copyH2D(ws.arena.buf, ws.gate_raw_s.offset, std.mem.sliceAsBytes(g_host));
    try m.device.copyH2D(ws.arena.buf, ws.rel_raw_s.offset, std.mem.sliceAsBytes(r_host));
    try m.device.copyH2D(ws.arena.buf, ws.sinks_s.offset, std.mem.sliceAsBytes(s_host));

    var max_pos_b: u32 = 0;
    for (sp_buf[0..m_queries]) |sp| {
        if (sp > max_pos_b) max_pos_b = sp;
    }
    const split_kv = decode.computeSplitKv(max_pos_b, 0);
    const num_splits_mq = max_pos_b / split_kv + 1;
    if (num_splits_mq > ws.max_splits) return error.OutOfMemory;

    const base_sp_args = abi.Hix2BatchedAttnSplitArgs{
        .q_raw_va = ws.q_raw_s.va,
        .q_scale_va = lay.q_scale_va,
        .rel_raw_va = ws.rel_raw_s.va,
        .rel_scale_va = lay.rel_scale_va,
        .rel_proj_t_va = lay.rel_proj_t_va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = vis.block_table_va,
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .m_batch = m_queries,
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
        .pad = 0,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rel_clip = cfg.rel_l2_clip_threshold,
        .log_alpha = cfg.log_scaling_alpha,
        .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
    };
    const base_rd_args = abi.Hix2BatchedAttnReduceArgs{
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .sinks_va = ws.sinks_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .out_va = ws.attn_out_s.va,
        .m_batch = m_queries,
        .num_heads = nh,
        .head_dim = D,
        .window = 0,
        .max_splits = ws.max_splits,
        .override_num_splits = 0,
    };

    const mq_args = abi.Hix2DecodeL3MqSplitArgs{
        .q_raw_va = ws.q_raw_s.va,
        .q_scale_va = lay.q_scale_va,
        .rel_raw_va = ws.rel_raw_s.va,
        .rel_scale_va = lay.rel_scale_va,
        .rel_proj_t_va = lay.rel_proj_t_va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = vis.block_table_va,
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .m_queries = m_queries,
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
        .shared_prefix_tokens = shared_prefix,
        .pad = 0,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rel_clip = cfg.rel_l2_clip_threshold,
        .log_alpha = cfg.log_scaling_alpha,
        .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
    };
    const mq_rd_args = abi.Hix2BatchedAttnReduceArgs{
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .sinks_va = ws.sinks_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .out_va = ws.attn_out_s.va,
        .m_batch = m_queries,
        .num_heads = nh,
        .head_dim = D,
        .window = 0,
        .max_splits = ws.max_splits,
        .override_num_splits = num_splits_mq,
    };
    const mq_k = if (m_queries <= 4)
        (if (kv_mode == .fp16) k.decode_l3_mq4_fp16 else k.decode_l3_mq4_i8)
    else
        (if (kv_mode == .fp16) k.decode_l3_mq8_fp16 else k.decode_l3_mq8_i8);

    if (verify_parity) {
        const ref_u16 = try allocator.alloc(u16, n_q);
        defer allocator.free(ref_u16);
        const got_u16 = try allocator.alloc(u16, n_q);
        defer allocator.free(got_u16);
        const ref_f = try allocator.alloc(f32, n_q);
        defer allocator.free(ref_f);
        const got_f = try allocator.alloc(f32, n_q);
        defer allocator.free(got_f);

        try m.device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits_mq, m_queries }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&base_sp_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&base_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(ref_u16), .{ .va = ws.attn_out_s.va, .offset = ws.attn_out_s.offset, .size = n_q * @sizeOf(u16) });

        try m.device.submitKernel(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&mq_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(got_u16), .{ .va = ws.attn_out_s.va, .offset = ws.attn_out_s.offset, .size = n_q * @sizeOf(u16) });

        for (0..n_q) |i| {
            ref_f[i] = @floatCast(layer0.f16BitsToF64(ref_u16[i]));
            got_f[i] = @floatCast(layer0.f16BitsToF64(got_u16[i]));
        }
        const st = layer0.compareF32(got_f, ref_f);
        if (st.rel_l2 > 5.0e-4) {
            try out.print("FAIL decode_l3_mq parity ({s}, {s}, q={d}, L={d}, shared={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
                tag, @tagName(kv_mode), m_queries, ctx_len, shared_prefix, st.rel_l2, st.max_abs,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] decode_l3_mq parity ({s}, {s}, q={d}, L={d}, shared={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
            tag, @tagName(kv_mode), m_queries, ctx_len, shared_prefix, st.rel_l2, st.max_abs,
        });
        try out.flush();
    }

    const warmup: usize = 3;
    const iters: usize = 15;
    var base_ns: [15]i64 = undefined;
    var mq_ns: [15]i64 = undefined;

    for (0..(warmup + iters)) |it| {
        const t0 = decode.nowNs();
        try m.device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits_mq, m_queries }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&base_sp_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&base_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        const dt: i64 = @intCast(decode.nowNs() - t0);
        if (it >= warmup) base_ns[it - warmup] = dt;
    }
    for (0..(warmup + iters)) |it| {
        const t0 = decode.nowNs();
        try m.device.submitKernel(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&mq_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        const dt: i64 = @intCast(decode.nowNs() - t0);
        if (it >= warmup) mq_ns[it - warmup] = dt;
    }
    std.mem.sort(i64, &base_ns, {}, std.sort.asc(i64));
    std.mem.sort(i64, &mq_ns, {}, std.sort.asc(i64));
    const base_ms = @as(f64, @floatFromInt(base_ns[iters / 2])) / 1.0e6;
    const l3_ms = @as(f64, @floatFromInt(mq_ns[iters / 2])) / 1.0e6;
    const rec_b: usize = PagerMod.headRecordBytes(kv_mode, D);
    const kv_bytes: f64 = @as(f64, @floatFromInt(@as(usize, ctx_len) * @as(usize, nkv) * 2 * rec_b));
    const eff_bw_gb_s: f64 = (kv_bytes / (l3_ms * 1.0e-3)) / 1.0e9;
    try out.print("[DECODE_L3_BENCH] kind={s} mode={s} q={d} L={d} splits={d} base_p50_ms={d:.3} l3_p50_ms={d:.3} speedup={d:.2}x kv_eff_bw={d:.1} GB/s\n", .{
        tag, @tagName(kv_mode), m_queries, ctx_len, num_splits_mq, base_ms, l3_ms, base_ms / l3_ms, eff_bw_gb_s,
    });
    try out.flush();
}

pub fn benchDecodeL3MultiQuerySuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const max_prefix: usize = 131_072;
    const extra_tail: usize = 64;
    const blocks_per_visit: usize = max_prefix / PagerMod.BLOCK_SIZE + 128; // 8320 blocks (~4.5 GiB full KV at fp16)
    var model = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, 8, blocks_per_visit, max_prefix + extra_tail);
    defer model.deinit();

    var ws = try BatchedDecodeWorkspace.init(device, mem_kind, &model);
    defer ws.deinit(device);

    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };
    for (modes) |km| {
        try setupSharedPrefix128kPager(&model, km, max_prefix, extra_tail, 8);
        // 1. Parity Gate A: Shared-Prefix c=4 & c=8 (pure shared 16384 AND mixed 16352 shared + 32 private)
        try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 4, 16384, 16384, false, true, out, "shared_pure");
        try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 8, 16384, 16384, false, true, out, "shared_pure");
        try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 8, 16384, 16352, false, true, out, "shared_mix32");

        // 2. Parity Gate B: DSpark causal verification K=2, 3, 4 at L=16384
        for ([_]u32{ 2, 3, 4 }) |kd| {
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, kd, 16384, 16384, true, true, out, "dspark");
        }

        // 3. Isolated Sweep across 16K / 32K / 128K
        for ([_]u32{ 32768, 131072 }) |clen| {
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 4, clen, clen, false, clen == 131072, out, "shared_pure");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 8, clen, clen, false, false, out, "shared_pure");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 2, clen, clen, true, false, out, "dspark");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 4, clen, clen, true, clen == 131072, out, "dspark");
        }
    }

    // 4. End-to-End 48-Visit Shared-Prefix Batch Concurrency (w8a16_fp16kv & w8a16_i8kv, c=4 & c=8 at 16K & 128K)
    const e2e_modes = [_]struct { label: []const u8, km: PagerMod.KvCacheMode }{
        .{ .label = "w8a16_fp16kv", .km = .fp16 },
        .{ .label = "w8a16_i8kv", .km = .int8_per32 },
    };
    const e2e_ctxs = [_]u32{ 16384, 131072 };
    const e2e_batches = [_]usize{ 4, 8 };
    const sids = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const warmup_e2e: usize = 3;
    const iters_e2e: usize = 10;

    for (e2e_modes) |em| {
        for (e2e_ctxs) |clen| {
            try setupSharedPrefix128kPager(&model, em.km, clen, extra_tail, 8);
            for (e2e_batches) |c_val| {
                var sp: [8]u32 = undefined;
                var toks: [8]u32 = undefined;
                var ref_out: [8]u32 = undefined;
                var l3_out: [8]u32 = undefined;
                for (0..c_val) |bi| {
                    sp[bi] = clen;
                    toks[bi] = @intCast(42 + bi * 13);
                }

                // Exact greedy token parity between shared_prefix=0 (baseline) and shared_prefix=clen (L3 MQ)
                try model.resetConvAndBarriers();
                try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], 0, ref_out[0..c_val], null);
                try model.resetConvAndBarriers();
                try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], clen, l3_out[0..c_val], null);
                for (0..c_val) |bi| {
                    if (ref_out[bi] != l3_out[bi]) {
                        try out.print("FAIL shared_prefix_e2e parity ({s}, ctx={d}, c={d}, bi={d}): ref={d} l3={d}\n", .{
                            em.label, clen, c_val, bi, ref_out[bi], l3_out[bi],
                        });
                        try out.flush();
                        return error.VerificationFailed;
                    }
                }

                var base_ns: [10]i64 = undefined;
                var l3_ns: [10]i64 = undefined;
                for (0..(warmup_e2e + iters_e2e)) |it| {
                    const t0 = decode.nowNs();
                    try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], 0, ref_out[0..c_val], null);
                    const dt: i64 = @intCast(decode.nowNs() - t0);
                    if (it >= warmup_e2e) base_ns[it - warmup_e2e] = dt;
                }
                for (0..(warmup_e2e + iters_e2e)) |it| {
                    const t0 = decode.nowNs();
                    try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], clen, l3_out[0..c_val], null);
                    const dt: i64 = @intCast(decode.nowNs() - t0);
                    if (it >= warmup_e2e) l3_ns[it - warmup_e2e] = dt;
                }
                std.mem.sort(i64, &base_ns, {}, std.sort.asc(i64));
                std.mem.sort(i64, &l3_ns, {}, std.sort.asc(i64));
                const base_ms = @as(f64, @floatFromInt(base_ns[iters_e2e / 2])) / 1.0e6;
                const l3_ms = @as(f64, @floatFromInt(l3_ns[iters_e2e / 2])) / 1.0e6;
                const base_agg = @as(f64, @floatFromInt(c_val)) * 1000.0 / base_ms;
                const l3_agg = @as(f64, @floatFromInt(c_val)) * 1000.0 / l3_ms;
                try out.print("[DECODE_L3_E2E] mode={s} ctx={d} c={d} parity=exact base_ms={d:.2} ({d:.2} tok/s) l3_ms={d:.2} ({d:.2} tok/s) speedup={d:.2}x\n", .{
                    em.label, clen, c_val, base_ms, base_agg, l3_ms, l3_agg, base_ms / l3_ms,
                });
                try out.flush();
            }
        }
    }
}

test "batched decode ABI sizes match C header" {
    try std.testing.expectEqual(@as(usize, 400), @sizeOf(abi.Hix2BatchedDenseMultiArgs));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(abi.Hix2BatchedAttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 176), @sizeOf(abi.Hix2DecodeL3MqSplitArgs));
}
