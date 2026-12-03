const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const vcn = @import("../hal/vcn.zig");
const cfg = @import("../model/inkling2_config.zig").Inkling2Config;
const decode = @import("../model/inkling2_decode.zig");
const prefill = @import("../model/inkling2_prefill.zig");
const batched_decode = @import("../model/inkling2_batched_decode.zig");
const dspark = @import("../model/inkling2_dspark.zig");
const vision = @import("../model/vision_host.zig");
const mm = @import("../server/multimodal_decode.zig");
const api = @import("../server/openai_anthropic.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const PagerMod = @import("../mem/kv_conv_pager.zig");
const RadixMod = @import("../mem/radix_tree.zig");
const HazardsMod = @import("../mem/hazards.zig");
const p2p_tp = @import("p2p_tp.zig");

pub const DEFAULT_MAX_ACTIVE_SEQS: usize = 8;
pub const MAX_ACTIVE_SEQS: usize = DEFAULT_MAX_ACTIVE_SEQS;
pub const MAX_ACTIVE_SEQS_LIMIT: usize = 64;
pub const DEFAULT_MAX_SNAPSHOTS: usize = 16;
pub const MAX_SNAPSHOTS_LIMIT: usize = 128;

pub const DenseMode = enum {
    auto,
    fp16,
    w8a16,
};

pub const VcnMode = enum {
    auto,
    off,
};

pub const SpeculatorKind = enum {
    dspark,
};

pub const SpeculatorMode = enum {
    auto,
    none,
    dspark,
};

pub const EngineConfig = struct {
    kv_mode: PagerMod.KvCacheMode = .int8_per32,
    dense_mode: DenseMode = .auto,
    speculator_mode: SpeculatorMode = .auto,
    spec_k_r: u32 = 3,
    vcn_mode: VcnMode = .auto,
    enable_megakernel: bool = true,
    max_active_seqs: usize = DEFAULT_MAX_ACTIVE_SEQS,
    max_snapshots: usize = DEFAULT_MAX_SNAPSHOTS,
    prefill_chunk: usize = 256,
    vision_max_cells: ?usize = null,
    vision_max_images: ?usize = null,
    blocks_per_visit: usize = 512,
    max_seq_len: usize = 4096,
};

pub fn parseSpeculatorMode(s: []const u8) !SpeculatorMode {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "none")) return .none;
    if (std.mem.eql(u8, s, "dspark")) return .dspark;
    return error.InvalidArgs;
}

pub fn parseSpeculatorKind(s: []const u8) !SpeculatorKind {
    if (std.mem.eql(u8, s, "dspark")) return .dspark;
    return error.InvalidArgs;
}

pub fn parseDenseMode(s: []const u8) !DenseMode {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "fp16")) return .fp16;
    if (std.mem.eql(u8, s, "w8a16")) return .w8a16;
    return error.InvalidArgs;
}

pub fn parseVcnMode(s: []const u8) !VcnMode {
    if (std.mem.eql(u8, s, "auto")) return .auto;
    if (std.mem.eql(u8, s, "off")) return .off;
    return error.InvalidArgs;
}

pub fn resolveDenseMode(mode: DenseMode, is_real_weights: bool) u32 {
    return switch (mode) {
        .auto => if (is_real_weights) abi.HIX2_DENSE_MODE_FP16 else abi.HIX2_DENSE_MODE_W8A16,
        .fp16 => abi.HIX2_DENSE_MODE_FP16,
        .w8a16 => abi.HIX2_DENSE_MODE_W8A16,
    };
}

pub fn validateEngineConfig(c: EngineConfig) !EngineConfig {
    if (c.max_active_seqs == 0 or c.max_active_seqs > MAX_ACTIVE_SEQS_LIMIT) return error.InvalidArgs;
    if (c.max_snapshots > MAX_SNAPSHOTS_LIMIT) return error.InvalidArgs;
    if (c.prefill_chunk < 32 or c.prefill_chunk > 2048) return error.InvalidArgs;
    if (c.spec_k_r == 0 or c.spec_k_r > 7) return error.InvalidArgs;
    if (c.max_seq_len < 128 or c.max_seq_len > cfg.max_position_embeddings) return error.InvalidArgs;
    if (c.blocks_per_visit < 16) return error.InvalidArgs;
    if (c.vision_max_cells) |vc| {
        if (vc < 16 or vc > 16384) return error.InvalidArgs;
    }
    if (c.vision_max_images) |vi| {
        if (vi == 0 or vi > 256) return error.InvalidArgs;
    }
    return c;
}

pub const TpRuntime = struct {
    world: u32,
    group: p2p_tp.TpGroup,
    models: [abi.HIX2_TP_MAX_WORLD]decode.MegaModel = undefined,
    workspaces: [abi.HIX2_TP_MAX_WORLD]prefill.PrefillWorkspace = undefined,
    b_workspaces: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeWorkspace = undefined,
    queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined,
    b_kernels: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeKernels = undefined,
    radices: [abi.HIX2_TP_MAX_WORLD]RadixMod.RadixTree = undefined,
};

pub const ActiveRequest = struct {
    in_use: bool = false,
    req_id: u64 = 0,
    phase: enum { needs_prefill, decoding } = .needs_prefill,
    prompt_tokens: []u32 = &.{},
    prefix_snap_target: usize = 0,
    prefill_cursor: usize = 0,
    seq_pos: u32 = 0,
    last_tok: u32 = 0,
    max_new_tokens: u32 = 32,
    generated: std.ArrayList(u32) = std.ArrayList(u32).empty,
    sampling: api.SamplingParams = .{},
    shared_prefix_len: usize = 0,
    eos_token_id: ?u32 = null,
    finished_reason: []const u8 = "length",
    has_vision: bool = false,
    vis_cursor: u32 = 0,
    vis_total: u32 = 0,
    last_taps_bf16: []u16 = &.{},
};

pub const CompletedOutput = struct {
    req_id: u64,
    tokens: []u32,
    prompt_tokens: usize,
    shared_prefix_matched: usize,
    finish_reason: []const u8,
};

pub const TokenDelta = struct {
    req_id: u64,
    token_id: u32,
    finished: bool,
    finish_reason: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
};

const SnapSlot = struct {
    used: bool = false,
    world: u32 = 1,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.SeqPrefixSnapshot = undefined,
};

const VramSnapSlot = struct {
    used: bool = false,
    world: u32 = 1,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.VramSeqSnapshot = undefined,
};

pub const PendingQueueItem = struct {
    req_id: u64,
    prompt_tokens: []u32,
    images: []mm.DecodedImage,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

pub const ContinuousBatchEngine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: hal.Signal,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    prefill_chunk: usize,

    m: decode.MegaModel,
    p_ws: prefill.PrefillWorkspace,
    b_ws: batched_decode.BatchedDecodeWorkspace,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,

    vit_k: ?vision.VisionKernels = null,
    vm: ?vision.VisionModel = null,
    q1: ?hal.QueueHandle = null,
    q1_sig: ?hal.Signal = null,
    vcn_ctx: ?vcn.VcnContext = null,
    dk: ?dspark.DsparkKernels = null,
    dm: ?dspark.DsparkModel = null,

    radix: RadixMod.RadixTree,
    hazards: HazardsMod.HazardTracker,
    snaps: []SnapSlot,
    vram_snaps: []VramSnapSlot,
    spec_snaps: [abi.HIX2_TP_MAX_WORLD]?prefill.VramSeqSnapshot = @splat(null),
    vis_owner_slot: ?usize = null,
    slots: []ActiveRequest,
    waiting: std.ArrayList(PendingQueueItem),
    deltas: std.ArrayList(TokenDelta),

    next_req_id: u64 = 1,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_vision_calls: u64 = 0,
    total_vcn_decodes: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    spec_k_r: u32 = 3,
    spec_ema: f32 = 0.6,
    enable_dspark: bool = true,
    enable_megakernel: bool = true,
    prng_state: u64 = 0x9E37_79B9_7F4A_7C15,
    tp: ?TpRuntime = null,

    fn allocEngineSlices(allocator: std.mem.Allocator, max_active_seqs: usize, max_snapshots: usize) !struct {
        slots: []ActiveRequest,
        snaps: []SnapSlot,
        vram_snaps: []VramSnapSlot,
    } {
        const slots = try allocator.alloc(ActiveRequest, max_active_seqs);
        errdefer allocator.free(slots);
        @memset(slots, ActiveRequest{});

        const snaps = try allocator.alloc(SnapSlot, max_snapshots);
        errdefer allocator.free(snaps);
        @memset(snaps, SnapSlot{});

        const vram_snaps = try allocator.alloc(VramSnapSlot, max_snapshots);
        @memset(vram_snaps, VramSnapSlot{});
        return .{ .slots = slots, .snaps = snaps, .vram_snaps = vram_snaps };
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        kv_mode: PagerMod.KvCacheMode,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
    ) !ContinuousBatchEngine {
        return initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = kv_mode,
            .prefill_chunk = 512,
        }, p3_k, bk, vk_opt);
    }

    pub fn initWithConfig(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        eng_cfg_in: EngineConfig,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
    ) !ContinuousBatchEngine {
        const ec = try validateEngineConfig(eng_cfg_in);
        const sl = try allocEngineSlices(allocator, ec.max_active_seqs, ec.max_snapshots);
        errdefer {
            allocator.free(sl.vram_snaps);
            allocator.free(sl.snaps);
            allocator.free(sl.slots);
        }

        const sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        var m = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, ec.kv_mode, ec.max_active_seqs, 256, 2048);
        errdefer m.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.init(device, mem_kind, &m);
        errdefer b_ws.deinit(device);

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        errdefer {
            if (vm_opt) |*vv| vv.deinit();
            if (q1_sig_opt) |qs| device.freeSignal(0, qs);
            if (q1_opt) |qh| device.destroyQueue(qh);
        }
        if (vk_opt != null) {
            q1_opt = try device.createQueue(0, .normal);
            q1_sig_opt = try device.allocSignal(0);
            vm_opt = try vision.VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 2,
            }, @intCast(ec.vision_max_cells orelse 128), @intCast(ec.vision_max_images orelse 16));
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .kv_mode = ec.kv_mode,
            .dense_mode = resolveDenseMode(ec.dense_mode, false),
            .prefill_chunk = ec.prefill_chunk,
            .m = m,
            .p_ws = p_ws,
            .b_ws = b_ws,
            .p3_k = p3_k,
            .bk = bk,
            .vit_k = vk_opt,
            .vm = vm_opt,
            .q1 = q1_opt,
            .q1_sig = q1_sig_opt,
            .radix = RadixMod.RadixTree.init(allocator),
            .hazards = HazardsMod.HazardTracker.init(),
            .snaps = sl.snaps,
            .vram_snaps = sl.vram_snaps,
            .slots = sl.slots,
            .waiting = std.ArrayList(PendingQueueItem).empty,
            .deltas = std.ArrayList(TokenDelta).empty,
            .spec_k_r = ec.spec_k_r,
            .enable_dspark = (ec.speculator_mode != .none),
            .enable_megakernel = ec.enable_megakernel,
        };
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        draft_vocab_path: ?[]const u8,
        kv_mode: PagerMod.KvCacheMode,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
        blocks_per_visit: usize,
        max_seq_len: usize,
    ) !ContinuousBatchEngine {
        return initFromPackWithConfig(allocator, io, device, q, mem_kind, pack_path, draft_vocab_path, .{
            .kv_mode = kv_mode,
            .blocks_per_visit = blocks_per_visit,
            .max_seq_len = max_seq_len,
        }, p3_k, bk, vk_opt, dk_opt);
    }

    pub fn initFromPackWithConfig(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        draft_vocab_path: ?[]const u8,
        eng_cfg_in: EngineConfig,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
    ) !ContinuousBatchEngine {
        const ec = try validateEngineConfig(eng_cfg_in);
        const sl = try allocEngineSlices(allocator, ec.max_active_seqs, ec.max_snapshots);
        errdefer {
            allocator.free(sl.vram_snaps);
            allocator.free(sl.snaps);
            allocator.free(sl.slots);
        }

        const sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        var m = try decode.MegaModel.initFromPack(allocator, device, mem_kind, pack_path, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false);
        errdefer m.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.init(device, mem_kind, &m);
        errdefer b_ws.deinit(device);

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        var dm_opt: ?dspark.DsparkModel = null;
        errdefer {
            if (dm_opt) |*dv| dv.deinit();
            if (vm_opt) |*vv| vv.deinit();
            if (q1_sig_opt) |qs| device.freeSignal(0, qs);
            if (q1_opt) |qh| device.destroyQueue(qh);
        }

        if (vk_opt != null or (dk_opt != null and ec.speculator_mode != .none)) {
            var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, true, false);
            defer stream.deinit();
            const flags = stream.header.meta.flags;
            if (vk_opt != null and (flags & 1) != 0) {
                q1_opt = try device.createQueue(0, .normal);
                q1_sig_opt = try device.allocSignal(0);
                vm_opt = try vision.VisionModel.initFromPack(allocator, device, mem_kind, &stream, @intCast(ec.vision_max_cells orelse 1024), @intCast(ec.vision_max_images orelse 32));
            }
            if (dk_opt != null and ec.speculator_mode != .none and (flags & 2) != 0) {
                var hot_ids: ?[]u32 = null;
                defer if (hot_ids) |hi| allocator.free(hi);
                if (draft_vocab_path) |dvp| {
                    hot_ids = try dspark.loadNpyInt32File(allocator, io, dvp);
                }
                dm_opt = try dspark.DsparkModel.initFromPack(
                    allocator,
                    device,
                    mem_kind,
                    &stream,
                    m.embed_table_va,
                    m.embed_norm_w_va,
                    m.lm_head_w_va,
                    hot_ids,
                    2,
                    ec.max_seq_len,
                );
            }
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .kv_mode = ec.kv_mode,
            .dense_mode = resolveDenseMode(ec.dense_mode, true),
            .prefill_chunk = ec.prefill_chunk,
            .m = m,
            .p_ws = p_ws,
            .b_ws = b_ws,
            .p3_k = p3_k,
            .bk = bk,
            .vit_k = vk_opt,
            .vm = vm_opt,
            .q1 = q1_opt,
            .q1_sig = q1_sig_opt,
            .dk = dk_opt,
            .dm = dm_opt,
            .radix = RadixMod.RadixTree.init(allocator),
            .hazards = HazardsMod.HazardTracker.init(),
            .snaps = sl.snaps,
            .vram_snaps = sl.vram_snaps,
            .slots = sl.slots,
            .waiting = std.ArrayList(PendingQueueItem).empty,
            .deltas = std.ArrayList(TokenDelta).empty,
            .spec_k_r = ec.spec_k_r,
            .enable_dspark = (dm_opt != null and ec.speculator_mode != .none),
            .enable_megakernel = ec.enable_megakernel,
        };
    }

    pub fn initTp(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        pack_path: ?[]const u8,
        draft_vocab_path: ?[]const u8,
        kv_mode: PagerMod.KvCacheMode,
        gpu_list: []const u32,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
        blocks_per_visit: usize,
        max_seq_len: usize,
    ) !ContinuousBatchEngine {
        return initTpWithConfig(allocator, io, device, q, hsaco_dir, topo, mem_kind, pack_path, draft_vocab_path, .{
            .kv_mode = kv_mode,
            .blocks_per_visit = blocks_per_visit,
            .max_seq_len = max_seq_len,
        }, gpu_list, p3_k, bk, vk_opt, dk_opt);
    }

    pub fn initTpWithConfig(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        pack_path: ?[]const u8,
        draft_vocab_path: ?[]const u8,
        eng_cfg_in: EngineConfig,
        gpu_list: []const u32,
        p3_k: prefill.Phase3Kernels,
        bk: batched_decode.BatchedDecodeKernels,
        vk_opt: ?vision.VisionKernels,
        dk_opt: ?dspark.DsparkKernels,
    ) !ContinuousBatchEngine {
        const w = gpu_list.len;
        if (w < 2 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
        const ec = try validateEngineConfig(eng_cfg_in);
        const sl = try allocEngineSlices(allocator, ec.max_active_seqs, ec.max_snapshots);
        errdefer {
            allocator.free(sl.vram_snaps);
            allocator.free(sl.snaps);
            allocator.free(sl.slots);
        }

        var tp_grp = try p2p_tp.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, 8 * 1024 * 1024);
        errdefer tp_grp.deinit();

        const sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        var m0 = if (pack_path) |pfp|
            try decode.MegaModel.initFromPackSharded(allocator, device, 0, mem_kind, pfp, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, @intCast(w), 0, tp_grp.state_vas[0])
        else
            try decode.MegaModel.initSharded(allocator, device, 0, mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, @intCast(w), 0, tp_grp.state_vas[0]);
        errdefer m0.deinit();
        try m0.resetAllSeqsForKvMode(ec.kv_mode);

        var p_ws0 = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m0);
        errdefer p_ws0.deinit(device);

        var b_ws0 = try batched_decode.BatchedDecodeWorkspace.init(device, mem_kind, &m0);
        errdefer b_ws0.deinit(device);

        var tp = TpRuntime{
            .world = @intCast(w),
            .group = tp_grp,
        };
        var q_init: usize = 1;
        var s_init: usize = 1;
        var m_init: usize = 1;
        var ws_init: usize = 1;
        var bws_init: usize = 1;
        var rad_init: usize = 1;
        errdefer {
            for (1..rad_init) |r| tp.radices[r].deinit();
            for (1..bws_init) |r| tp.b_workspaces[r].deinit(device);
            for (1..ws_init) |r| tp.workspaces[r].deinit(device);
            for (1..m_init) |r| tp.models[r].deinit();
            for (1..s_init) |r| device.freeSignal(@intCast(r), tp.sigs[r]);
            for (1..q_init) |r| device.destroyQueue(tp.queues[r]);
        }

        for (1..w) |r| {
            tp.kernels[r] = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), vk_opt != null);
            tp.b_kernels[r] = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), tp.kernels[r]);
            tp.queues[r] = try device.createQueue(@intCast(r), .high);
            q_init = r + 1;
            tp.sigs[r] = try device.allocSignal(@intCast(r));
            s_init = r + 1;
            try device.submitBarrier(tp.queues[r], &.{}, &tp.sigs[r]);
            try device.waitSignal(tp.queues[r], &tp.sigs[r], 5_000_000_000);

            tp.models[r] = if (pack_path) |pfp|
                try decode.MegaModel.initFromPackSharded(allocator, device, @intCast(r), mem_kind, pfp, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, @intCast(w), @intCast(r), tp_grp.state_vas[r])
            else
                try decode.MegaModel.initSharded(allocator, device, @intCast(r), mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, @intCast(w), @intCast(r), tp_grp.state_vas[r]);
            m_init = r + 1;
            try tp.models[r].resetAllSeqsForKvMode(ec.kv_mode);

            tp.workspaces[r] = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &tp.models[r]);
            ws_init = r + 1;

            tp.b_workspaces[r] = try batched_decode.BatchedDecodeWorkspace.init(device, mem_kind, &tp.models[r]);
            bws_init = r + 1;

            tp.radices[r] = RadixMod.RadixTree.init(allocator);
            rad_init = r + 1;
        }

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        var dm_opt: ?dspark.DsparkModel = null;
        errdefer {
            if (dm_opt) |*dv| dv.deinit();
            if (vm_opt) |*vv| vv.deinit();
            if (q1_sig_opt) |qs| device.freeSignal(0, qs);
            if (q1_opt) |qh| device.destroyQueue(qh);
        }
        if (vk_opt != null or (dk_opt != null and ec.speculator_mode != .none)) {
            if (pack_path) |pfp| {
                var stream = try hix2pack.Hix2PackStream.open(allocator, pfp, true, false);
                defer stream.deinit();
                const flags = stream.header.meta.flags;
                if (vk_opt != null and (flags & 1) != 0) {
                    q1_opt = try device.createQueue(0, .normal);
                    q1_sig_opt = try device.allocSignal(0);
                    vm_opt = try vision.VisionModel.initFromPack(allocator, device, mem_kind, &stream, @intCast(ec.vision_max_cells orelse 1024), @intCast(ec.vision_max_images orelse 32));
                }
                if (dk_opt != null and ec.speculator_mode != .none and (flags & 2) != 0) {
                    var hot_ids: ?[]u32 = null;
                    defer if (hot_ids) |hi| allocator.free(hi);
                    if (draft_vocab_path) |dvp| {
                        hot_ids = try dspark.loadNpyInt32File(allocator, io, dvp);
                    }
                    dm_opt = try dspark.DsparkModel.initFromPack(
                        allocator,
                        device,
                        mem_kind,
                        &stream,
                        m0.embed_table_va,
                        m0.embed_norm_w_va,
                        0,
                        hot_ids,
                        2,
                        ec.max_seq_len,
                    );
                }
            } else if (vk_opt != null) {
                q1_opt = try device.createQueue(0, .normal);
                q1_sig_opt = try device.allocSignal(0);
                vm_opt = try vision.VisionModel.initSynthetic(allocator, device, mem_kind, .{
                    .dim = 128,
                    .mlp_dim = 256,
                    .proj_dim = 256,
                    .out_dim = 256,
                    .num_layers = 2,
                }, @intCast(ec.vision_max_cells orelse 128), @intCast(ec.vision_max_images orelse 16));
            }
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .kv_mode = ec.kv_mode,
            .dense_mode = resolveDenseMode(ec.dense_mode, pack_path != null),
            .prefill_chunk = ec.prefill_chunk,
            .m = m0,
            .p_ws = p_ws0,
            .b_ws = b_ws0,
            .p3_k = p3_k,
            .bk = bk,
            .vit_k = vk_opt,
            .vm = vm_opt,
            .q1 = q1_opt,
            .q1_sig = q1_sig_opt,
            .dk = dk_opt,
            .dm = dm_opt,
            .radix = RadixMod.RadixTree.init(allocator),
            .hazards = HazardsMod.HazardTracker.init(),
            .snaps = sl.snaps,
            .vram_snaps = sl.vram_snaps,
            .slots = sl.slots,
            .waiting = std.ArrayList(PendingQueueItem).empty,
            .deltas = std.ArrayList(TokenDelta).empty,
            .spec_k_r = ec.spec_k_r,
            .enable_dspark = (dm_opt != null and ec.speculator_mode != .none),
            .enable_megakernel = ec.enable_megakernel,
            .tp = tp,
        };
    }

    fn stopAllPersistentWorkers(self: *ContinuousBatchEngine) void {
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                tp.models[r].stopPersistentWorker();
            }
        }
        self.m.stopPersistentWorker();
    }

    pub fn deinit(self: *ContinuousBatchEngine) void {
        self.stopAllPersistentWorkers();
        self.clearRadixCache();
        for (&self.spec_snaps) |*sp_opt| {
            if (sp_opt.*) |*sp| {
                sp.deinit(self.device);
                sp_opt.* = null;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use) {
                self.allocator.free(sl.prompt_tokens);
                if (sl.last_taps_bf16.len > 0) self.allocator.free(sl.last_taps_bf16);
                sl.generated.deinit(self.allocator);
                sl.in_use = false;
            }
        }
        for (self.waiting.items) |*wi| {
            self.allocator.free(wi.prompt_tokens);
            for (wi.images) |*im| im.deinit();
            self.allocator.free(wi.images);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        self.radix.deinit();
        if (self.dm) |*d| d.deinit();
        if (self.vm) |*v| v.deinit();
        if (self.vcn_ctx) |*vc| vc.deinit();
        if (self.q1_sig) |qs| self.device.freeSignal(0, qs);
        if (self.q1) |qh| self.device.destroyQueue(qh);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                tp.radices[r].deinit();
                tp.b_workspaces[r].deinit(self.device);
                tp.workspaces[r].deinit(self.device);
                tp.models[r].deinit();
                self.device.freeSignal(@intCast(r), tp.sigs[r]);
                self.device.destroyQueue(tp.queues[r]);
            }
            tp.group.deinit();
            self.tp = null;
        }
        self.allocator.free(self.vram_snaps);
        self.allocator.free(self.snaps);
        self.allocator.free(self.slots);
        self.b_ws.deinit(self.device);
        self.p_ws.deinit(self.device);
        self.m.deinit();
        self.device.freeSignal(0, self.sig);
    }

    pub fn clearRadixCache(self: *ContinuousBatchEngine) void {
        _ = self.radix.clearAll(&self.m.pager);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                _ = tp.radices[r].clearAll(&tp.models[r].pager);
            }
        }
        for (self.snaps) |*ss| {
            if (ss.used) {
                for (0..ss.world) |r| {
                    ss.snaps[r].deinit(self.allocator);
                }
                ss.used = false;
            }
        }
        for (self.vram_snaps) |*vs| {
            if (vs.used) {
                for (0..vs.world) |r| {
                    vs.snaps[r].deinit(self.device);
                }
                vs.used = false;
            }
        }
    }

    pub fn hasActiveWork(self: *const ContinuousBatchEngine) bool {
        if (self.waiting.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn enqueue(
        self: *ContinuousBatchEngine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (prompt_tokens.len == 0) return error.InvalidPrompt;
        const id = self.next_req_id;
        self.next_req_id += 1;
        const owned = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(owned);
        try self.waiting.append(self.allocator, .{
            .req_id = id,
            .prompt_tokens = owned,
            .images = images,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return id;
    }

    pub fn takeDeltas(self: *ContinuousBatchEngine, allocator: std.mem.Allocator) ![]TokenDelta {
        const res = try allocator.dupe(TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return res;
    }

    fn purgeDeltasForReq(self: *ContinuousBatchEngine, req_id: u64) void {
        var di: usize = self.deltas.items.len;
        while (di > 0) {
            di -= 1;
            if (self.deltas.items[di].req_id == req_id) {
                _ = self.deltas.orderedRemove(di);
            }
        }
    }

    pub fn cancelRequest(self: *ContinuousBatchEngine, req_id: u64) bool {
        if (req_id == 0) return false;
        for (self.waiting.items, 0..) |wi, idx| {
            if (wi.req_id == req_id) {
                const removed = self.waiting.orderedRemove(idx);
                self.allocator.free(removed.prompt_tokens);
                for (removed.images) |*im| im.deinit();
                self.allocator.free(removed.images);
                self.purgeDeltasForReq(req_id);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots, 0..) |*sl, si| {
            if (sl.in_use and sl.req_id == req_id) {
                self.stopAllPersistentWorkers();
                self.m.pager.freeSequence(si);
                if (self.tp) |*tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| tp.models[r].pager.freeSequence(si);
                }
                self.allocator.free(sl.prompt_tokens);
                if (sl.last_taps_bf16.len > 0) self.allocator.free(sl.last_taps_bf16);
                sl.generated.deinit(self.allocator);
                if (self.vis_owner_slot == si) self.vis_owner_slot = null;
                sl.* = .{};
                self.purgeDeltasForReq(req_id);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    pub fn attachVcn(self: *ContinuousBatchEngine, drm_render_minor: u32) !void {
        if (drm_render_minor == 0) return;
        if (self.vcn_ctx) |*vc| vc.deinit();
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
    }

    pub fn snapshotMetrics(self: *const ContinuousBatchEngine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = if (self.tp) |tp| tp.world else 1,
            .kv_blocks_free = self.m.pager.freeBlocksRemaining(5),
            .kv_blocks_total = self.m.pager.blocks_per_visit,
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_megakernel_steps = self.total_megakernel_steps,
            .total_spec_steps = self.total_spec_steps,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_vision_calls = self.total_vision_calls,
            .total_vcn_decodes = self.total_vcn_decodes,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    fn zeroSeqConvStatesForModel(self: *const ContinuousBatchEngine, m: *const decode.MegaModel, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const z_buf = try self.allocator.alloc(u8, h_bytes);
        defer self.allocator.free(z_buf);
        @memset(z_buf, 0);

        for (0..PagerMod.NUM_VISITS) |v| {
            try self.device.copyH2D(m.arena.buf, m.pager.k_state_slices[v].offset + seq_idx * k_bytes, z_buf[0..k_bytes]);
            try self.device.copyH2D(m.arena.buf, m.pager.v_state_slices[v].offset + seq_idx * k_bytes, z_buf[0..k_bytes]);
            try self.device.copyH2D(m.arena.buf, m.pager.attn_state_slices[v].offset + seq_idx * h_bytes, z_buf);
            try self.device.copyH2D(m.arena.buf, m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes, z_buf);
        }
    }

    fn zeroSeqConvStates(self: *const ContinuousBatchEngine, seq_idx: usize) !void {
        try self.zeroSeqConvStatesForModel(&self.m, seq_idx);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                try self.zeroSeqConvStatesForModel(&tp.models[r], seq_idx);
            }
        }
    }

    fn useVramSnaps(self: *const ContinuousBatchEngine) bool {
        return self.p3_k.copy_bytes_u32 != null and (self.m.is_real_weights or self.tp != null);
    }

    fn allocSnapSlot(self: *ContinuousBatchEngine) ?u32 {
        if (self.useVramSnaps()) {
            for (self.vram_snaps, 0..) |*vs, idx| {
                if (!vs.used) return @intCast(idx);
            }
            return null;
        }
        for (self.snaps, 0..) |*ss, idx| {
            if (!ss.used) return @intCast(idx);
        }
        return null;
    }

    fn savePrefixSnapToSlot(self: *ContinuousBatchEngine, seq_idx: usize, prefix_len: usize, ss_idx: u32) !void {
        const w: usize = if (self.tp) |*tp| @intCast(tp.world) else 1;
        if (self.useVramSnaps()) {
            if (ss_idx >= self.vram_snaps.len) return;
            var vs = VramSnapSlot{ .used = true, .world = @intCast(w) };
            var inited: usize = 0;
            errdefer {
                for (0..inited) |r| vs.snaps[r].deinit(self.device);
            }
            for (0..w) |r| {
                const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                const q = if (r == 0) self.q else self.tp.?.queues[r];
                const sig = if (r == 0) &self.sig else &self.tp.?.sigs[r];
                const copy_k = if (r == 0) self.p3_k.copy_bytes_u32.? else self.tp.?.kernels[r].copy_bytes_u32.?;
                vs.snaps[r] = try prefill.VramSeqSnapshot.init(self.device, m, prefix_len);
                inited = r + 1;
                try vs.snaps[r].saveFromSeq(m, q, sig, copy_k, seq_idx);
            }
            self.vram_snaps[ss_idx] = vs;
        } else {
            if (ss_idx >= self.snaps.len) return;
            var cs = SnapSlot{ .used = true, .world = @intCast(w) };
            var inited: usize = 0;
            errdefer {
                for (0..inited) |r| cs.snaps[r].deinit(self.allocator);
            }
            for (0..w) |r| {
                const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                cs.snaps[r] = try prefill.SeqPrefixSnapshot.init(self.allocator, m, prefix_len);
                inited = r + 1;
                try cs.snaps[r].saveFromSeq(m, seq_idx);
            }
            self.snaps[ss_idx] = cs;
        }
    }

    fn restorePrefixSnapToSeq(self: *ContinuousBatchEngine, ss_idx: u32, matched_tokens: usize, seq_idx: usize) !bool {
        const w: usize = if (self.tp) |*tp| @intCast(tp.world) else 1;
        if (self.useVramSnaps()) {
            if (ss_idx >= self.vram_snaps.len) return false;
            const vs = &self.vram_snaps[ss_idx];
            if (!vs.used or vs.world != w) return false;
            self.stopAllPersistentWorkers();
            for (0..w) |r| {
                const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                const q = if (r == 0) self.q else self.tp.?.queues[r];
                const sig = if (r == 0) &self.sig else &self.tp.?.sigs[r];
                const copy_k = if (r == 0) self.p3_k.copy_bytes_u32.? else self.tp.?.kernels[r].copy_bytes_u32.?;
                try vs.snaps[r].restoreToSeq(m, q, sig, copy_k, seq_idx);
            }
            return true;
        } else {
            if (ss_idx >= self.snaps.len) return false;
            const cs = &self.snaps[ss_idx];
            if (!cs.used or cs.world != w or matched_tokens > cfg.sliding_window_size) return false;
            for (0..w) |r| {
                const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                try cs.snaps[r].restoreToSeq(m, seq_idx);
            }
            return true;
        }
    }

    fn saveSpecSnaps(self: *ContinuousBatchEngine, seq_idx: usize) !void {
        const w: usize = if (self.tp) |*tp| @intCast(tp.world) else 1;
        for (0..w) |r| {
            const m: *const decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
            const q = if (r == 0) self.q else self.tp.?.queues[r];
            const sig = if (r == 0) &self.sig else &self.tp.?.sigs[r];
            const copy_k = if (r == 0) self.p3_k.copy_bytes_u32.? else self.tp.?.kernels[r].copy_bytes_u32.?;
            if (self.spec_snaps[r] == null or self.spec_snaps[r].?.prefix_tokens < cfg.sliding_window_size) {
                if (self.spec_snaps[r]) |*sp| sp.deinit(self.device);
                self.spec_snaps[r] = try prefill.VramSeqSnapshot.init(self.device, m, cfg.sliding_window_size);
            }
            try self.spec_snaps[r].?.saveFromSeq(m, q, sig, copy_k, seq_idx);
        }
    }

    fn restoreSpecSnapsAndTruncate(self: *ContinuousBatchEngine, seq_idx: usize, pos_before: usize) !void {
        const w: usize = if (self.tp) |*tp| @intCast(tp.world) else 1;
        for (0..w) |r| {
            const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
            const q = if (r == 0) self.q else self.tp.?.queues[r];
            const sig = if (r == 0) &self.sig else &self.tp.?.sigs[r];
            const copy_k = if (r == 0) self.p3_k.copy_bytes_u32.? else self.tp.?.kernels[r].copy_bytes_u32.?;
            try self.spec_snaps[r].?.restoreToSeq(m, q, sig, copy_k, seq_idx);
            m.pager.truncateSequence(seq_idx, pos_before);
        }
    }

    fn runAsyncVisionIfNeeded(self: *ContinuousBatchEngine, item: *PendingQueueItem) !u32 {
        if (item.images.len == 0) return 0;
        const vk = self.vit_k orelse return 0;
        const vm = &(self.vm orelse return 0);
        const q1 = self.q1 orelse return 0;
        const q1_sig = &(self.q1_sig orelse return 0);

        const grids = try self.allocator.alloc([2]u32, item.images.len);
        defer self.allocator.free(grids);
        for (item.images, 0..) |img, i| {
            const rows: u32 = (img.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
            const cols: u32 = (img.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
            grids[i] = .{ rows, cols };
        }
        var plan = try vision.VisionPlan.build(self.allocator, grids);
        defer plan.deinit();

        if (plan.num_cells > vm.max_cells or grids.len > vm.max_images) return 0;
        self.stopAllPersistentWorkers();

        if (vk.rgb_to_cells != null and vk.nv12_to_cells != null) {
            try vm.uploadPlanTables(&plan);
            var cell_base: u32 = 0;
            for (item.images, 0..) |img, gi| {
                const rows = grids[gi][0];
                const cols = grids[gi][1];
                if (img.jpeg_bytes) |jb| {
                    var vctx = &(self.vcn_ctx orelse return error.Unsupported);
                    if (vctx.probe.vcn_jpeg_rings == 0) return error.Unsupported;
                    var dbuf = try vctx.decodeJpegToDmabuf(jb);
                    defer dbuf.deinit(vctx);
                    const kfd_buf = try self.device.importDmabuf(0, dbuf.dmabuf_fd, dbuf.bo_size);
                    defer self.device.freeMem(kfd_buf);
                    try vm.packNv12ToCellsAsync(
                        q1,
                        vk,
                        kfd_buf.va,
                        kfd_buf.va + dbuf.uv_offset,
                        dbuf.width,
                        dbuf.height,
                        dbuf.y_pitch,
                        dbuf.uv_pitch,
                        dbuf.is_gray,
                        cell_base,
                        rows,
                        cols,
                        q1_sig,
                    );
                    try self.device.waitSignal(q1, q1_sig, 5_000_000_000);
                    self.total_vcn_decodes += 1;
                } else if (img.rgb.len > 0) {
                    const stage = try self.device.allocMem(0, img.rgb.len, .host_pinned);
                    defer self.device.freeMem(stage);
                    try self.device.copyH2D(stage, 0, img.rgb);
                    try vm.packRgbToCellsAsync(q1, vk, stage.va, img.width, img.height, img.width, cell_base, rows, cols, q1_sig);
                    try self.device.waitSignal(q1, q1_sig, 5_000_000_000);
                }
                cell_base += rows * cols;
            }
            try vm.encodeDeviceAsync(q1, vk, &plan, q1_sig);
        } else {
            var prep = try mm.preprocessImages(self.allocator, item.images);
            defer prep.deinit();
            try vm.encodeAsync(q1, vk, prep.pixels_f16, &plan, q1_sig);
        }
        try self.device.submitBarrier(self.q, &.{q1_sig.*}, null);
        self.total_vision_calls += 1;
        return plan.num_cells;
    }

    fn admitWaiting(self: *ContinuousBatchEngine) !void {
        while (self.waiting.items.len > 0) {
            if (self.waiting.items[0].images.len > 0 and self.vis_owner_slot != null) break;
            var free_slot: ?usize = null;
            for (self.slots, 0..) |sl, i| {
                if (!sl.in_use) {
                    free_slot = i;
                    break;
                }
            }
            const s_idx = free_slot orelse break;

            var item = self.waiting.orderedRemove(0);
            defer {
                for (item.images) |*im| im.deinit();
                self.allocator.free(item.images);
            }

            const n_vis_cells = try self.runAsyncVisionIfNeeded(&item);
            try self.zeroSeqConvStates(s_idx);

            var start_pos: usize = 0;
            var snap_target: usize = 0;
            const match = try self.radix.bindPrefixToSeq(&self.m.pager, s_idx, item.prompt_tokens);
            if (self.tp) |*tp| {
                const w: usize = @intCast(tp.world);
                for (1..w) |r| {
                    const m_r = try tp.radices[r].bindPrefixToSeq(&tp.models[r].pager, s_idx, item.prompt_tokens);
                    std.debug.assert(m_r.matched_tokens == match.matched_tokens and m_r.snapshot_slot == match.snapshot_slot);
                }
            }
            if (match.matched_tokens > 0 and match.matched_tokens < item.prompt_tokens.len) {
                if (match.snapshot_slot) |ss| {
                    if (match.snapshot_tokens == match.matched_tokens and try self.restorePrefixSnapToSeq(ss, match.matched_tokens, s_idx)) {
                        start_pos = match.matched_tokens;
                        self.total_radix_hits += 1;
                        self.total_prefill_tokens_saved += start_pos;
                    }
                }
            }
            if (start_pos == 0 and match.matched_tokens > 0) {
                self.m.pager.freeSequence(s_idx);
                if (self.tp) |*tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| tp.models[r].pager.freeSequence(s_idx);
                }
            }
            const max_blk_prefix = ((item.prompt_tokens.len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
            const snap_cap: usize = if (self.useVramSnaps()) item.prompt_tokens.len else cfg.sliding_window_size;
            if (start_pos == 0 and max_blk_prefix >= RadixMod.BLOCK_SIZE and max_blk_prefix <= snap_cap) {
                snap_target = max_blk_prefix;
            }

            if (n_vis_cells > 0) self.vis_owner_slot = s_idx;

            self.slots[s_idx] = .{
                .in_use = true,
                .req_id = item.req_id,
                .phase = .needs_prefill,
                .prompt_tokens = item.prompt_tokens,
                .prefix_snap_target = snap_target,
                .prefill_cursor = start_pos,
                .seq_pos = @intCast(start_pos),
                .last_tok = 0,
                .max_new_tokens = item.sampling.max_tokens,
                .generated = std.ArrayList(u32).empty,
                .sampling = item.sampling,
                .shared_prefix_len = start_pos,
                .eos_token_id = item.eos_token_id,
                .has_vision = (n_vis_cells > 0),
                .vis_cursor = 0,
                .vis_total = n_vis_cells,
            };
        }
    }

    fn sampleFromLogits(self: *ContinuousBatchEngine, logits_in: []const f32, p: api.SamplingParams, already_softcapped: bool) !u32 {
        const V = logits_in.len;
        if (p.temperature <= 0.0) {
            var best_idx: usize = 0;
            var best_v: f32 = logits_in[0];
            for (1..V) |i| {
                if (logits_in[i] > best_v) {
                    best_v = logits_in[i];
                    best_idx = i;
                }
            }
            return @intCast(best_idx);
        }

        const inv_t = 1.0 / p.temperature;
        var max_s: f64 = -std.math.inf(f64);
        for (0..V) |i| {
            const raw: f64 = @floatCast(logits_in[i]);
            const soft: f64 = if (already_softcapped) raw else (@as(f64, decode.SOFTCAP) * std.math.tanh(raw / @as(f64, decode.SOFTCAP)));
            const s = soft * inv_t;
            if (s > max_s) max_s = s;
        }
        const probs = try self.allocator.alloc(f64, V);
        defer self.allocator.free(probs);
        var sum_p: f64 = 0.0;
        for (0..V) |i| {
            const raw: f64 = @floatCast(logits_in[i]);
            const soft: f64 = if (already_softcapped) raw else (@as(f64, decode.SOFTCAP) * std.math.tanh(raw / @as(f64, decode.SOFTCAP)));
            const ep = @exp(soft * inv_t - max_s);
            probs[i] = ep;
            sum_p += ep;
        }
        // Deterministic xorshift64* PRNG seeded with req_seed if given
        var x = if (p.seed != 0) p.seed ^ self.prng_state else self.prng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.prng_state = x *% 0x2545F4914F6CDD1D;
        const u = @as(f64, @floatFromInt(self.prng_state >> 11)) / @as(f64, 1 << 53);

        const target = u * sum_p;
        var cdf: f64 = 0.0;
        for (0..V) |i| {
            cdf += probs[i];
            if (cdf >= target) return @intCast(i);
        }
        return @intCast(V - 1);
    }

    fn recordCompletedRequest(self: *ContinuousBatchEngine, slot_idx: usize, tok: u32) !void {
        var sl = &self.slots[slot_idx];
        try sl.generated.append(self.allocator, tok);
        const hit_eos = if (sl.eos_token_id) |eid| tok == eid else false;
        const done = hit_eos or (sl.generated.items.len >= sl.max_new_tokens);
        const fr: []const u8 = if (hit_eos) "stop" else if (done) "length" else "";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = done,
            .finish_reason = fr,
            .prompt_tokens = sl.prompt_tokens.len,
            .completion_tokens = sl.generated.items.len,
        });

        if (done) {
            self.m.pager.freeSequence(slot_idx);
            if (self.tp) |*tp| {
                const w: usize = @intCast(tp.world);
                for (1..w) |r| tp.models[r].pager.freeSequence(slot_idx);
            }
            self.allocator.free(sl.prompt_tokens);
            if (sl.last_taps_bf16.len > 0) {
                self.allocator.free(sl.last_taps_bf16);
                sl.last_taps_bf16 = &.{};
            }
            if (self.vis_owner_slot == slot_idx) self.vis_owner_slot = null;
            sl.generated.deinit(self.allocator);
            sl.in_use = false;
            self.total_requests_completed += 1;
        }
    }

    /// Executes one decode-first continuous-batching step:
    ///   1. Admits waiting requests (with RadixTree prefix cache lookup + Queue 1 ViT).
    ///   2. Runs one batched decode step for all active decoding sequences (engaging L3
    ///      multi-query shared-prefix attention when `c >= 4` and shared prefix >= 256).
    ///   3. Runs up to one chunk (`<= prefill_chunk`) for the next `.needs_prefill` request.
    pub fn step(self: *ContinuousBatchEngine) !bool {
        try self.admitWaiting();
        if (!self.hasActiveWork()) return false;

        // 1. Decode-first: collect all currently decoding slots
        var dec_slots: [MAX_ACTIVE_SEQS_LIMIT]usize = undefined;
        var dec_tokens: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_pos: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_seq_ids: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_out: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var need_logits = false;
        var min_shared: u32 = std.math.maxInt(u32);
        var n_dec: usize = 0;

        for (self.slots, 0..) |sl, si| {
            if (sl.in_use and sl.phase == .decoding) {
                dec_slots[n_dec] = si;
                dec_tokens[n_dec] = sl.last_tok;
                dec_pos[n_dec] = sl.seq_pos;
                dec_seq_ids[n_dec] = @intCast(si);
                if (sl.sampling.temperature > 0.0) need_logits = true;
                min_shared = @min(min_shared, @as(u32, @intCast(sl.shared_prefix_len)));
                try self.m.pager.ensureRangeAllVisits(si, sl.seq_pos, 2);
                if (self.tp) |*tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| {
                        try tp.models[r].pager.ensureRangeAllVisits(si, sl.seq_pos, 2);
                    }
                }
                n_dec += 1;
            }
        }

        if (n_dec > 0) {
            if (self.tp) |*tp| {
                const w: usize = @intCast(tp.world);
                const H = cfg.hidden_size;
                try self.m.pager.syncTablesToDevice(self.device, &self.m.arena);
                for (1..w) |r| {
                    try tp.models[r].pager.syncTablesToDevice(self.device, &tp.models[r].arena);
                }

                const solo_slot_idx = dec_slots[0];
                const solo_sl = &self.slots[solo_slot_idx];
                const can_spec = (n_dec == 1) and
                    self.enable_dspark and
                    (self.dm != null) and
                    (self.dk != null) and
                    (self.p3_k.copy_bytes_u32 != null) and
                    (solo_slot_idx < self.dm.?.cfg_m.max_reqs) and
                    (solo_sl.sampling.temperature == 0.0) and
                    (solo_sl.last_taps_bf16.len == decode.NUM_TAPS * H) and
                    (solo_sl.generated.items.len + 1 < solo_sl.max_new_tokens) and
                    (@as(usize, solo_sl.seq_pos) + self.spec_k_r + 2 < self.m.pager.max_seq_len) and
                    (self.m.pager.freeBlocksRemaining(5) > 4);

                if (can_spec) {
                    self.stopAllPersistentWorkers();
                    var m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined;
                    var p_ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*prefill.PrefillWorkspace = undefined;
                    var queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
                    var sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                    var kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined;
                    m_ptrs[0] = &self.m;
                    p_ws_ptrs[0] = &self.p_ws;
                    queues[0] = self.q;
                    sigs[0] = self.sig;
                    kernels[0] = self.p3_k;
                    for (1..w) |r| {
                        m_ptrs[r] = &tp.models[r];
                        p_ws_ptrs[r] = &tp.workspaces[r];
                        queues[r] = tp.queues[r];
                        sigs[r] = tp.sigs[r];
                        kernels[r] = tp.kernels[r];
                    }

                    var dm = &(self.dm.?);
                    const dk = self.dk.?;
                    const k_r: u32 = @min(self.spec_k_r, @min(@as(u32, @intCast(solo_sl.max_new_tokens - solo_sl.generated.items.len - 1)), 6));
                    const pos_before: usize = solo_sl.seq_pos;
                    const use_hot = (dm.hot_vocab_len > 0);

                    try self.saveSpecSnaps(solo_slot_idx);

                    var draft_toks: [6]u32 = undefined;
                    try dm.runDraftStepForReq(
                        self.q,
                        &self.sig,
                        dk,
                        solo_slot_idx,
                        solo_sl.last_tok,
                        solo_sl.seq_pos,
                        solo_sl.last_taps_bf16,
                        0,
                        k_r,
                        use_hot,
                        draft_toks[0..k_r],
                        null,
                        null,
                        null,
                        null,
                    );

                    var ver_in: [7]u32 = undefined;
                    ver_in[0] = solo_sl.last_tok;
                    for (0..k_r) |i| ver_in[1 + i] = draft_toks[i];
                    const ver_n: usize = @as(usize, k_r) + 1;
                    var ver_out: [7]u32 = undefined;
                    const ver_taps = try self.allocator.alloc(u16, ver_n * decode.NUM_TAPS * H);
                    defer self.allocator.free(ver_taps);

                    try prefill.runVerifySeqRange48VisitTp(
                        m_ptrs[0..w],
                        p_ws_ptrs[0..w],
                        queues[0..w],
                        sigs[0..w],
                        kernels[0..w],
                        &tp.group,
                        self.kv_mode,
                        solo_slot_idx,
                        pos_before,
                        ver_in[0..ver_n],
                        ver_out[0..ver_n],
                        ver_taps,
                    );
                    try tp.group.checkAbort();
                    self.sig = sigs[0];
                    for (1..w) |r| tp.sigs[r] = sigs[r];

                    var accepted: usize = 0;
                    while (accepted < k_r) : (accepted += 1) {
                        if (ver_out[accepted] != draft_toks[accepted]) break;
                    }

                    var commit_n: usize = 0;
                    var finished_in_spec = false;
                    for (0..(accepted + 1)) |ci| {
                        const ctok = ver_out[ci];
                        commit_n += 1;
                        const hit_eos = if (solo_sl.eos_token_id) |eid| ctok == eid else false;
                        const hit_len = (solo_sl.generated.items.len + commit_n >= solo_sl.max_new_tokens);
                        if (hit_eos or hit_len) {
                            finished_in_spec = true;
                            break;
                        }
                    }

                    self.total_spec_steps += 1;
                    self.total_spec_proposed += k_r;
                    self.total_spec_accepted += accepted;
                    const step_acc_rate = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(k_r));
                    self.spec_ema = 0.8 * self.spec_ema + 0.2 * step_acc_rate;
                    if (self.spec_ema > 0.70 and self.spec_k_r < 6) {
                        self.spec_k_r += 1;
                    } else if (self.spec_ema < 0.35 and self.spec_k_r > 1) {
                        self.spec_k_r -= 1;
                    }

                    if (!finished_in_spec and commit_n < ver_n) {
                        try self.restoreSpecSnapsAndTruncate(solo_slot_idx, pos_before);
                        try prefill.runPrefillSeqRange48VisitTpEx(
                            m_ptrs[0..w],
                            p_ws_ptrs[0..w],
                            queues[0..w],
                            sigs[0..w],
                            kernels[0..w],
                            &tp.group,
                            self.kv_mode,
                            solo_slot_idx,
                            pos_before,
                            ver_in[0..commit_n],
                            false,
                            null,
                            null,
                            0,
                            null,
                            null,
                        );
                        try tp.group.checkAbort();
                        self.sig = sigs[0];
                        for (1..w) |r| tp.sigs[r] = sigs[r];
                    }

                    if (!finished_in_spec and commit_n > 0) {
                        var ctx_pos: [7]u32 = undefined;
                        for (0..commit_n) |ci| ctx_pos[ci] = @intCast(pos_before + ci);
                        const tap_elems = commit_n * decode.NUM_TAPS * H;
                        try dm.precomputeContextKv(self.q, &self.sig, dk, ver_taps[0..tap_elems], ctx_pos[0..commit_n], solo_slot_idx);
                        const last_tap_src = ver_taps[(commit_n - 1) * decode.NUM_TAPS * H ..][0 .. decode.NUM_TAPS * H];
                        @memcpy(solo_sl.last_taps_bf16, last_tap_src);
                    }

                    const next_pos: u32 = @intCast(pos_before + commit_n);
                    const last_committed = ver_out[commit_n - 1];
                    for (0..commit_n) |ci| {
                        if (solo_sl.in_use) {
                            solo_sl.seq_pos = next_pos;
                            solo_sl.last_tok = last_committed;
                            try self.recordCompletedRequest(solo_slot_idx, ver_out[ci]);
                        }
                    }
                    self.total_decode_steps += commit_n;
                } else if (n_dec == 1 and self.enable_megakernel and (self.m.is_real_weights or !need_logits or solo_sl.sampling.temperature > 0.0)) {
                    try self.m.bindPersistentSeq(solo_slot_idx);
                    try self.m.startPersistentWorker(self.q, &self.sig, self.bk.decode_megakernel);
                    for (1..w) |r| {
                        try tp.models[r].bindPersistentSeq(solo_slot_idx);
                        try tp.models[r].startPersistentWorker(tp.queues[r], &tp.sigs[r], tp.kernels[r].decode_megakernel);
                    }

                    const need_w_logits = (solo_sl.sampling.temperature > 0.0);
                    var doorbells: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    doorbells[0] = try self.m.submitRingDecodeStepOpt(solo_slot_idx, solo_sl.seq_pos, solo_sl.last_tok, self.kv_mode, self.dense_mode, false, decode.SOFTCAP, need_w_logits);
                    for (1..w) |r| {
                        doorbells[r] = try tp.models[r].submitRingDecodeStepOpt(solo_slot_idx, solo_sl.seq_pos, solo_sl.last_tok, self.kv_mode, self.dense_mode, false, decode.SOFTCAP, need_w_logits);
                    }

                    var tok0: u32 = 0;
                    for (0..w) |r| {
                        const mr: *decode.MegaModel = if (r == 0) &self.m else &tp.models[r];
                        const dec = try mr.waitRingDecodeStep(doorbells[r]);
                        if (r == 0) tok0 = dec.token_id else if (dec.token_id != tok0) return error.VerificationFailed;
                    }
                    try tp.group.checkAbort();

                    var final_tok = tok0;
                    if (solo_sl.sampling.temperature > 0.0) {
                        const full_lg = try self.allocator.alloc(f32, self.m.vocab_size);
                        defer self.allocator.free(full_lg);
                        for (0..w) |r| {
                            const mr: *const decode.MegaModel = if (r == 0) &self.m else &tp.models[r];
                            const raw_l = @as([*]const f32, @ptrCast(@alignCast(mr.out_logits_host_buf.host_ptr.?)))[0..mr.vocab_local];
                            @memcpy(full_lg[mr.vocab_start .. mr.vocab_start + mr.vocab_local], raw_l);
                        }
                        final_tok = try self.sampleFromLogits(full_lg, solo_sl.sampling, true);
                    }

                    self.total_megakernel_steps += 1;
                    self.total_decode_steps += 1;
                    if (solo_sl.in_use) {
                        solo_sl.seq_pos += 1;
                        solo_sl.last_tok = final_tok;
                        try self.recordCompletedRequest(solo_slot_idx, final_tok);
                    }
                } else {
                    self.stopAllPersistentWorkers();
                    var m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined;
                    var b_ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*batched_decode.BatchedDecodeWorkspace = undefined;
                    var queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
                    var sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                    var b_kernels: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeKernels = undefined;
                    m_ptrs[0] = &self.m;
                    b_ws_ptrs[0] = &self.b_ws;
                    queues[0] = self.q;
                    sigs[0] = self.sig;
                    b_kernels[0] = self.bk;
                    for (1..w) |r| {
                        m_ptrs[r] = &tp.models[r];
                        b_ws_ptrs[r] = &tp.b_workspaces[r];
                        queues[r] = tp.queues[r];
                        sigs[r] = tp.sigs[r];
                        b_kernels[r] = tp.b_kernels[r];
                    }

                    var samp_arr: [MAX_ACTIVE_SEQS_LIMIT]prefill.SamplingParams = undefined;
                    if (need_logits) {
                        for (0..n_dec) |di| {
                            const sp = self.slots[dec_slots[di]].sampling;
                            samp_arr[di] = .{
                                .temperature = sp.temperature,
                                .top_k = sp.top_k,
                                .top_p = sp.top_p,
                                .seed = sp.seed,
                            };
                        }
                    }

                    const l3_prefix: u32 = if (n_dec >= 4 and min_shared >= 256 and min_shared != std.math.maxInt(u32)) min_shared else 0;
                    var off: usize = 0;
                    while (off < n_dec) {
                        const chunk = @min(n_dec - off, abi.HIX2_MAX_BATCH_DECODE);
                        const end = off + chunk;
                        _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(chunk * @as(usize, self.m.vocab_local) * 4));
                        try batched_decode.runBatchedDecodeStepTp(
                            m_ptrs[0..w],
                            b_ws_ptrs[0..w],
                            queues[0..w],
                            sigs[0..w],
                            b_kernels[0..w],
                            &tp.group,
                            self.kv_mode,
                            self.dense_mode,
                            dec_tokens[off..end],
                            dec_pos[off..end],
                            dec_seq_ids[off..end],
                            l3_prefix,
                            if (need_logits) samp_arr[off..end] else null,
                            dec_out[off..end],
                            null,
                        );
                        self.hazards.flushBarrier();
                        try tp.group.checkAbort();
                        off = end;
                    }
                    self.sig = sigs[0];
                    for (1..w) |r| tp.sigs[r] = sigs[r];
                    self.total_decode_steps += 1;

                    for (0..n_dec) |di| {
                        const si = dec_slots[di];
                        const tok = dec_out[di];
                        if (self.slots[si].in_use) {
                            self.slots[si].seq_pos += 1;
                            self.slots[si].last_tok = tok;
                            try self.recordCompletedRequest(si, tok);
                        }
                    }
                }
            } else {
                try self.m.pager.syncTablesToDevice(self.device, &self.m.arena);
                const H = cfg.hidden_size;

                const solo_slot_idx = dec_slots[0];
                const solo_sl = &self.slots[solo_slot_idx];
                const can_spec = (n_dec == 1) and
                    self.enable_dspark and
                    (self.dm != null) and
                    (self.dk != null) and
                    (self.p3_k.copy_bytes_u32 != null) and
                    (solo_slot_idx < self.dm.?.cfg_m.max_reqs) and
                    (solo_sl.sampling.temperature == 0.0) and
                    (solo_sl.last_taps_bf16.len == decode.NUM_TAPS * H) and
                    (solo_sl.generated.items.len + 1 < solo_sl.max_new_tokens) and
                    (@as(usize, solo_sl.seq_pos) + self.spec_k_r + 2 < self.m.pager.max_seq_len) and
                    (self.m.pager.freeBlocksRemaining(5) > 4);

                if (can_spec) {
                    self.stopAllPersistentWorkers();
                    var dm = &(self.dm.?);
                    const dk = self.dk.?;
                    const k_r: u32 = @min(self.spec_k_r, @min(@as(u32, @intCast(solo_sl.max_new_tokens - solo_sl.generated.items.len - 1)), 6));
                    const pos_before: usize = solo_sl.seq_pos;
                    const use_hot = (dm.hot_vocab_len > 0);

                    try self.saveSpecSnaps(solo_slot_idx);

                    var draft_toks: [6]u32 = undefined;
                    try dm.runDraftStepForReq(
                        self.q,
                        &self.sig,
                        dk,
                        solo_slot_idx,
                        solo_sl.last_tok,
                        solo_sl.seq_pos,
                        solo_sl.last_taps_bf16,
                        0,
                        k_r,
                        use_hot,
                        draft_toks[0..k_r],
                        null,
                        null,
                        null,
                        null,
                    );

                    var ver_in: [7]u32 = undefined;
                    ver_in[0] = solo_sl.last_tok;
                    for (0..k_r) |i| ver_in[1 + i] = draft_toks[i];
                    const ver_n: usize = @as(usize, k_r) + 1;
                    var ver_out: [7]u32 = undefined;
                    const ver_taps = try self.allocator.alloc(u16, ver_n * decode.NUM_TAPS * H);
                    defer self.allocator.free(ver_taps);

                    try prefill.runVerifySeqRange48Visit(
                        &self.m,
                        &self.p_ws,
                        self.q,
                        &self.sig,
                        self.p3_k,
                        self.kv_mode,
                        solo_slot_idx,
                        pos_before,
                        ver_in[0..ver_n],
                        .{},
                        ver_out[0..ver_n],
                        ver_taps,
                    );

                    var accepted: usize = 0;
                    while (accepted < k_r) : (accepted += 1) {
                        if (ver_out[accepted] != draft_toks[accepted]) break;
                    }

                    var commit_n: usize = 0;
                    var finished_in_spec = false;
                    for (0..(accepted + 1)) |ci| {
                        const ctok = ver_out[ci];
                        commit_n += 1;
                        const hit_eos = if (solo_sl.eos_token_id) |eid| ctok == eid else false;
                        const hit_len = (solo_sl.generated.items.len + commit_n >= solo_sl.max_new_tokens);
                        if (hit_eos or hit_len) {
                            finished_in_spec = true;
                            break;
                        }
                    }

                    self.total_spec_steps += 1;
                    self.total_spec_proposed += k_r;
                    self.total_spec_accepted += accepted;
                    const step_acc_rate = @as(f32, @floatFromInt(accepted)) / @as(f32, @floatFromInt(k_r));
                    self.spec_ema = 0.8 * self.spec_ema + 0.2 * step_acc_rate;
                    if (self.spec_ema > 0.70 and self.spec_k_r < 6) {
                        self.spec_k_r += 1;
                    } else if (self.spec_ema < 0.35 and self.spec_k_r > 1) {
                        self.spec_k_r -= 1;
                    }

                    if (!finished_in_spec and commit_n < ver_n) {
                        try self.restoreSpecSnapsAndTruncate(solo_slot_idx, pos_before);
                        try prefill.runPrefillSeqRange48Visit(
                            &self.m,
                            &self.p_ws,
                            self.q,
                            &self.sig,
                            self.p3_k,
                            self.kv_mode,
                            solo_slot_idx,
                            pos_before,
                            ver_in[0..commit_n],
                            false,
                            null,
                            null,
                        );
                    }

                    if (!finished_in_spec and commit_n > 0) {
                        var ctx_pos: [7]u32 = undefined;
                        for (0..commit_n) |ci| ctx_pos[ci] = @intCast(pos_before + ci);
                        try dm.precomputeContextKv(
                            self.q,
                            &self.sig,
                            dk,
                            ver_taps[0 .. commit_n * decode.NUM_TAPS * H],
                            ctx_pos[0..commit_n],
                            solo_slot_idx,
                        );
                        @memcpy(
                            solo_sl.last_taps_bf16,
                            ver_taps[(commit_n - 1) * decode.NUM_TAPS * H ..][0 .. decode.NUM_TAPS * H],
                        );
                    }

                    const next_pos: u32 = @intCast(pos_before + commit_n);
                    const last_committed = ver_out[commit_n - 1];
                    for (0..commit_n) |ci| {
                        if (solo_sl.in_use) {
                            solo_sl.seq_pos = next_pos;
                            solo_sl.last_tok = last_committed;
                            try self.recordCompletedRequest(solo_slot_idx, ver_out[ci]);
                        }
                    }
                    self.total_decode_steps += commit_n;
                } else if (n_dec == 1 and self.enable_megakernel and (solo_sl.sampling.temperature == 0.0) and (self.m.is_real_weights or !need_logits)) {
                    try self.m.bindPersistentSeq(solo_slot_idx);
                    try self.m.startPersistentWorker(self.q, &self.sig, self.bk.decode_megakernel);
                    const m_db = try self.m.submitRingDecodeStepOpt(
                        solo_slot_idx,
                        solo_sl.seq_pos,
                        solo_sl.last_tok,
                        self.kv_mode,
                        self.dense_mode,
                        false,
                        decode.SOFTCAP,
                        false,
                    );
                    const m_out = try self.m.waitRingDecodeStep(m_db);
                    self.total_megakernel_steps += 1;
                    self.total_decode_steps += 1;
                    if (solo_sl.in_use) {
                        solo_sl.seq_pos += 1;
                        solo_sl.last_tok = m_out.token_id;
                        try self.recordCompletedRequest(solo_slot_idx, m_out.token_id);
                    }
                } else {
                    self.m.stopPersistentWorker();
                    const use_gpu_sampling = need_logits and self.bk.sample_logits != null;
                    var samp_arr: [MAX_ACTIVE_SEQS_LIMIT]prefill.SamplingParams = undefined;
                    if (use_gpu_sampling) {
                        for (0..n_dec) |di| {
                            const sp = self.slots[dec_slots[di]].sampling;
                            samp_arr[di] = .{
                                .temperature = sp.temperature,
                                .top_k = sp.top_k,
                                .top_p = sp.top_p,
                                .seed = sp.seed,
                            };
                        }
                    }
                    const max_chunk = @min(n_dec, abi.HIX2_MAX_BATCH_DECODE);
                    const logits_buf = if (need_logits and !use_gpu_sampling) try self.allocator.alloc(f32, max_chunk * @as(usize, self.m.vocab_size)) else null;
                    defer if (logits_buf) |lb| self.allocator.free(lb);

                    const l3_prefix: u32 = if (n_dec >= 4 and min_shared >= 256 and min_shared != std.math.maxInt(u32)) min_shared else 0;
                    var off: usize = 0;
                    while (off < n_dec) {
                        const chunk = @min(n_dec - off, abi.HIX2_MAX_BATCH_DECODE);
                        const end = off + chunk;
                        const lb_chunk: ?[]f32 = if (logits_buf) |lb| lb[0 .. chunk * @as(usize, self.m.vocab_size)] else null;
                        _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(chunk * @as(usize, self.m.vocab_size) * 4));
                        try batched_decode.runBatchedDecodeStepWithSampling(
                            &self.m,
                            &self.b_ws,
                            self.q,
                            &self.sig,
                            self.bk,
                            self.kv_mode,
                            self.dense_mode,
                            dec_tokens[off..end],
                            dec_pos[off..end],
                            dec_seq_ids[off..end],
                            l3_prefix,
                            if (use_gpu_sampling) samp_arr[off..end] else null,
                            dec_out[off..end],
                            lb_chunk,
                        );
                        self.hazards.flushBarrier();

                        for (0..chunk) |ci| {
                            const di = off + ci;
                            const si = dec_slots[di];
                            const tok = if (lb_chunk) |lb|
                                try self.sampleFromLogits(lb[ci * @as(usize, self.m.vocab_size) ..][0..self.m.vocab_size], self.slots[si].sampling, false)
                            else
                                dec_out[di];

                            if (self.slots[si].in_use) {
                                self.slots[si].seq_pos += 1;
                                self.slots[si].last_tok = tok;
                                try self.recordCompletedRequest(si, tok);
                            }
                        }
                        off = end;
                    }
                    self.total_decode_steps += 1;
                }
            }
        }

        // 2. Chunked prefill for the first waiting `.needs_prefill` request
        for (self.slots, 0..) |*sl, si| {
            if (sl.in_use and sl.phase == .needs_prefill) {
                self.m.stopPersistentWorker();
                const target_end: usize = if (sl.prefix_snap_target > sl.prefill_cursor)
                    sl.prefix_snap_target
                else
                    sl.prompt_tokens.len;
                const rem = target_end - sl.prefill_cursor;
                const cur_m = @min(self.prefill_chunk, rem);
                const is_prompt_end = (sl.prefill_cursor + cur_m == sl.prompt_tokens.len);

                var vis_positions = std.ArrayList(u32).empty;
                defer vis_positions.deinit(self.allocator);
                var vis_chunk_va: u64 = 0;
                if (sl.has_vision and self.vm != null) {
                    const vm = &(self.vm.?);
                    for (sl.prompt_tokens[sl.prefill_cursor..][0..cur_m], 0..) |tid, local_i| {
                        if (tid == cfg.image_token_id) {
                            try vis_positions.append(self.allocator, @intCast(local_i));
                        }
                    }
                    if (vis_positions.items.len > 0) {
                        if (sl.vis_cursor + vis_positions.items.len <= sl.vis_total) {
                            vis_chunk_va = vm.out_va + @as(u64, sl.vis_cursor) * cfg.hidden_size * @sizeOf(u16);
                            sl.vis_cursor += @intCast(vis_positions.items.len);
                        } else {
                            vis_positions.clearRetainingCapacity();
                        }
                    }
                }

                var first_tok: u32 = 0;
                if (self.tp) |*tp| {
                    const w: usize = @intCast(tp.world);
                    self.stopAllPersistentWorkers();

                    var m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined;
                    var ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*prefill.PrefillWorkspace = undefined;
                    var queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
                    var sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                    var kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined;
                    m_ptrs[0] = &self.m;
                    ws_ptrs[0] = &self.p_ws;
                    queues[0] = self.q;
                    sigs[0] = self.sig;
                    kernels[0] = self.p3_k;
                    for (1..w) |r| {
                        m_ptrs[r] = &tp.models[r];
                        ws_ptrs[r] = &tp.workspaces[r];
                        queues[r] = tp.queues[r];
                        sigs[r] = tp.sigs[r];
                        kernels[r] = tp.kernels[r];
                    }

                    var vis_e_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vis_p_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    const v_cnt: u32 = @intCast(vis_positions.items.len);
                    if (v_cnt > 0) {
                        const vis_bytes = @as(usize, v_cnt) * cfg.hidden_size * @sizeOf(u16);
                        const vis_host = try self.allocator.alloc(u8, vis_bytes);
                        defer self.allocator.free(vis_host);
                        const vm = &(self.vm.?);
                        const vis_off: usize = @intCast(vis_chunk_va - vm.arena.buf.va);
                        try vm.arena.copyOut(self.device, vis_host, .{ .va = vis_chunk_va, .offset = vis_off, .size = vis_bytes });
                        for (0..w) |r| {
                            try ws_ptrs[r].arena.copyIn(self.device, .{ .va = ws_ptrs[r].hq_s.va, .offset = ws_ptrs[r].hq_s.offset, .size = vis_bytes }, vis_host);
                            try ws_ptrs[r].arena.copyIn(self.device, .{ .va = ws_ptrs[r].vis_pos_s.va, .offset = ws_ptrs[r].vis_pos_s.offset, .size = vis_positions.items.len * @sizeOf(u32) }, std.mem.sliceAsBytes(vis_positions.items));
                            vis_e_vas[r] = ws_ptrs[r].hq_s.va;
                            vis_p_vas[r] = ws_ptrs[r].vis_pos_s.va;
                        }
                    }

                    const want_taps = is_prompt_end and self.dm != null and (si < self.dm.?.cfg_m.max_reqs);
                    if (want_taps and sl.last_taps_bf16.len == 0) {
                        sl.last_taps_bf16 = try self.allocator.alloc(u16, decode.NUM_TAPS * cfg.hidden_size);
                    }

                    _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, cur_m * cfg.hidden_size * 4);
                    try prefill.runPrefillSeqRange48VisitTpEx(
                        m_ptrs[0..w],
                        ws_ptrs[0..w],
                        queues[0..w],
                        sigs[0..w],
                        kernels[0..w],
                        &tp.group,
                        self.kv_mode,
                        si,
                        sl.prefill_cursor,
                        sl.prompt_tokens[sl.prefill_cursor..][0..cur_m],
                        is_prompt_end,
                        if (v_cnt > 0) vis_e_vas[0..w] else null,
                        if (v_cnt > 0) vis_p_vas[0..w] else null,
                        v_cnt,
                        if (want_taps) sl.last_taps_bf16 else null,
                        if (is_prompt_end) &first_tok else null,
                    );
                    self.hazards.flushBarrier();
                    try tp.group.checkAbort();
                    self.sig = sigs[0];
                    for (1..w) |r| tp.sigs[r] = sigs[r];

                    self.total_prefill_tokens_computed += cur_m;
                    sl.prefill_cursor += cur_m;
                    sl.seq_pos = @intCast(sl.prefill_cursor);

                    // Checkpoint prefix snapshot + insert into mirrored RadixTrees when reaching snap_target
                    if (sl.prefix_snap_target > 0 and sl.prefill_cursor == sl.prefix_snap_target) {
                        if (self.allocSnapSlot()) |ss_idx| {
                            try self.savePrefixSnapToSlot(si, sl.prefix_snap_target, ss_idx);
                            _ = try self.radix.insertFromSeq(&self.m.pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], ss_idx);
                            for (1..w) |r| {
                                _ = try tp.radices[r].insertFromSeq(&tp.models[r].pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], ss_idx);
                            }
                        } else {
                            _ = try self.radix.insertFromSeq(&self.m.pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], null);
                            for (1..w) |r| {
                                _ = try tp.radices[r].insertFromSeq(&tp.models[r].pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], null);
                            }
                        }
                        sl.shared_prefix_len = sl.prefix_snap_target;
                        sl.prefix_snap_target = 0;
                    }

                    if (is_prompt_end) {
                        if (self.vis_owner_slot == si) self.vis_owner_slot = null;
                        if (want_taps) {
                            var dm = &(self.dm.?);
                            if (self.dk) |dk| {
                                const last_p = [1]u32{@intCast(sl.seq_pos - 1)};
                                try dm.precomputeContextKv(self.q, &self.sig, dk, sl.last_taps_bf16, &last_p, si);
                            }
                        }
                        if (sl.sampling.temperature > 0.0) {
                            const full_lg = try self.allocator.alloc(f32, self.m.vocab_size);
                            defer self.allocator.free(full_lg);
                            for (0..w) |r| {
                                const mr = m_ptrs[r];
                                const seg = try self.allocator.alloc(f32, mr.vocab_local);
                                defer self.allocator.free(seg);
                                try mr.arena.copyOut(self.device, std.mem.sliceAsBytes(seg), mr.out_logits_slice);
                                @memcpy(full_lg[mr.vocab_start .. mr.vocab_start + mr.vocab_local], seg);
                            }
                            first_tok = try self.sampleFromLogits(full_lg, sl.sampling, true);
                        }
                        sl.last_tok = first_tok;
                        sl.phase = .decoding;
                        try self.recordCompletedRequest(si, first_tok);
                    }
                    break;
                }

                const use_gpu_sampling = is_prompt_end and (sl.sampling.temperature > 0.0) and (self.p3_k.sample_logits != null);
                const need_prefill_logits = is_prompt_end and (sl.sampling.temperature > 0.0) and !use_gpu_sampling;
                const lg_buf = if (need_prefill_logits) try self.allocator.alloc(f32, self.m.vocab_size) else null;
                defer if (lg_buf) |lb| self.allocator.free(lb);

                const want_taps = is_prompt_end and self.dm != null;
                if (want_taps and sl.last_taps_bf16.len == 0) {
                    sl.last_taps_bf16 = try self.allocator.alloc(u16, decode.NUM_TAPS * cfg.hidden_size);
                }
                const pre_samp = prefill.SamplingParams{
                    .temperature = sl.sampling.temperature,
                    .top_k = sl.sampling.top_k,
                    .top_p = sl.sampling.top_p,
                    .seed = sl.sampling.seed,
                };

                _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, cur_m * cfg.hidden_size * 4);
                try prefill.runPrefillSeqRange48VisitEx(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    sl.prefill_cursor,
                    sl.prompt_tokens[sl.prefill_cursor..][0..cur_m],
                    is_prompt_end,
                    if (vis_positions.items.len > 0) vis_chunk_va else null,
                    if (vis_positions.items.len > 0) vis_positions.items else null,
                    if (use_gpu_sampling) pre_samp else .{},
                    lg_buf,
                    if (want_taps) sl.last_taps_bf16 else null,
                    if (is_prompt_end) &first_tok else null,
                );
                self.hazards.flushBarrier();
                self.total_prefill_tokens_computed += cur_m;
                sl.prefill_cursor += cur_m;
                sl.seq_pos = @intCast(sl.prefill_cursor);

                // Checkpoint prefix snapshot + insert into RadixTree when reaching snap_target
                if (sl.prefix_snap_target > 0 and sl.prefill_cursor == sl.prefix_snap_target) {
                    if (self.allocSnapSlot()) |ss_idx| {
                        try self.savePrefixSnapToSlot(si, sl.prefix_snap_target, ss_idx);
                        _ = try self.radix.insertFromSeq(&self.m.pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], ss_idx);
                    } else {
                        _ = try self.radix.insertFromSeq(&self.m.pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], null);
                    }
                    sl.shared_prefix_len = sl.prefix_snap_target;
                    sl.prefix_snap_target = 0;
                }

                if (is_prompt_end) {
                    if (self.vis_owner_slot == si) self.vis_owner_slot = null;
                    if (want_taps) {
                        var dm = &(self.dm.?);
                        if (self.dk) |dk| {
                            const last_p = [1]u32{@intCast(sl.seq_pos - 1)};
                            try dm.precomputeContextKv(self.q, &self.sig, dk, sl.last_taps_bf16, &last_p, si);
                        }
                    }
                    if (lg_buf) |lb| {
                        first_tok = try self.sampleFromLogits(lb, sl.sampling, false);
                    }
                    sl.last_tok = first_tok;
                    sl.phase = .decoding;
                    try self.recordCompletedRequest(si, first_tok);
                }
                break; // One prefill chunk per step so decode steps keep priority
            }
        }
        return true;
    }
};

pub fn runSchedulerBenchSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    var eng = try ContinuousBatchEngine.init(allocator, device, q, mem_kind, .int8_per32, p3_k, bk, vk);
    defer eng.deinit();

    const free_at_start = eng.m.pager.freeBlocksRemaining(5);

    // Build shared 256-token system prompt + distinct 16-token suffixes -> total 272 tokens
    const prefix_len: usize = 256;
    const total_len: usize = 272;
    var prompt_a: [total_len]u32 = undefined;
    var prompt_b: [total_len]u32 = undefined;
    for (0..total_len) |i| {
        const base: u32 = @intCast((i * 17 + 42) % (decode.VOCAB_SIZE - 16) + 8);
        prompt_a[i] = base;
        prompt_b[i] = if (i < prefix_len) base else @intCast((i * 31 + 199) % (decode.VOCAB_SIZE - 16) + 8);
    }

    // 1. Cold solo reference for prompt_b (zero prefix cache yet!)
    var cold_b = std.ArrayList(u32).empty;
    defer cold_b.deinit(allocator);
    {
        const id_b = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_b) try cold_b.append(allocator, d.token_id);
            }
        }
        eng.clearRadixCache();
    }
    try std.testing.expectEqual(@as(usize, 6), cold_b.items.len);

    // 2. Warm prompt_a to populate RadixTree, then fire 4 concurrent prompt_b clones concurrently
    //    verifying RadixTree hit, exact token parity vs cold_b, and L3 shared-prefix decode!
    {
        var warm_a = std.ArrayList(u32).empty;
        defer warm_a.deinit(allocator);
        const id_a = try eng.enqueue(&prompt_a, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_a) try warm_a.append(allocator, d.token_id);
            }
        }
        try std.testing.expectEqual(@as(usize, 4), warm_a.items.len);
    }

    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);

    const hits_before = eng.total_radix_hits;
    var batch_ids: [4]u64 = undefined;
    var batch_toks: [4]std.ArrayList(u32) = .{
        std.ArrayList(u32).empty,
        std.ArrayList(u32).empty,
        std.ArrayList(u32).empty,
        std.ArrayList(u32).empty,
    };
    defer for (&batch_toks) |*bt| bt.deinit(allocator);

    for (0..4) |bi| {
        batch_ids[bi] = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
    }
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            for (0..4) |bi| {
                if (d.req_id == batch_ids[bi]) try batch_toks[bi].append(allocator, d.token_id);
            }
        }
    }
    var ts1: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts1);
    const ms = @as(f64, @floatFromInt((@as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec) - (@as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec))) / 1.0e6;

    const hits_after = eng.total_radix_hits;
    if (hits_after < hits_before + 4) return error.VerificationFailed;
    for (0..4) |bi| {
        if (!std.mem.eql(u32, batch_toks[bi].items, cold_b.items)) {
            try out.print("FAIL sched_radix_parity stream {d}: cold={any} batch={any}\n", .{
                bi, cold_b.items, batch_toks[bi].items,
            });
            return error.VerificationFailed;
        }
    }

    eng.clearRadixCache();
    const free_at_end = eng.m.pager.freeBlocksRemaining(5);
    if (free_at_end != free_at_start) {
        try out.print("FAIL sched KV block leak: start={d} end={d}\n", .{ free_at_start, free_at_end });
        return error.VerificationFailed;
    }

    try out.print(
        "[PASS] continuous_batch_sched (4x concurrent radix-hit P=256->272 gen=6): exact_parity=24/24 radix_hits={d} saved_tok={d} wall={d:.2} ms kv_leaks=0 hazards_avoided={d}\n",
        .{ hits_after - hits_before, eng.total_prefill_tokens_saved, ms, eng.hazards.hazards_avoided },
    );
}

pub fn runSchedulerBenchSuiteTp(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const w = gpu_list.len;
    var eng = try ContinuousBatchEngine.initTp(
        allocator,
        io,
        device,
        q,
        hsaco_dir,
        topo,
        mem_kind,
        null,
        null,
        .int8_per32,
        gpu_list,
        p3_k,
        bk,
        vk,
        null,
        512,
        2048,
    );
    defer eng.deinit();

    var free_at_start: [abi.HIX2_TP_MAX_WORLD]usize = undefined;
    free_at_start[0] = eng.m.pager.freeBlocksRemaining(5);
    for (1..w) |r| free_at_start[r] = eng.tp.?.models[r].pager.freeBlocksRemaining(5);

    const prefix_len: usize = 256;
    const total_len: usize = 272;
    var prompt_a: [total_len]u32 = undefined;
    var prompt_b: [total_len]u32 = undefined;
    for (0..total_len) |i| {
        const base: u32 = @intCast((i * 17 + 42) % (decode.VOCAB_SIZE - 16) + 8);
        prompt_a[i] = base;
        prompt_b[i] = if (i < prefix_len) base else @intCast((i * 31 + 199) % (decode.VOCAB_SIZE - 16) + 8);
    }

    // 1. Cold solo reference for prompt_b
    var cold_b = std.ArrayList(u32).empty;
    defer cold_b.deinit(allocator);
    {
        const id_b = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_b) try cold_b.append(allocator, d.token_id);
            }
        }
        eng.clearRadixCache();
    }
    try std.testing.expectEqual(@as(usize, 6), cold_b.items.len);

    // 2. Warm prompt_a to populate mirrored RadixTrees + per-rank VRAM snapshots
    {
        var warm_a = std.ArrayList(u32).empty;
        defer warm_a.deinit(allocator);
        const id_a = try eng.enqueue(&prompt_a, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_a) try warm_a.append(allocator, d.token_id);
            }
        }
        try std.testing.expectEqual(@as(usize, 4), warm_a.items.len);
    }

    // 3. Fire MAX_ACTIVE_SEQS (8) concurrent prompt_b clones concurrently on TP
    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);

    const hits_before = eng.total_radix_hits;
    var batch_ids: [MAX_ACTIVE_SEQS]u64 = undefined;
    var batch_toks: [MAX_ACTIVE_SEQS]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty);
    defer for (&batch_toks) |*bt| bt.deinit(allocator);

    for (0..MAX_ACTIVE_SEQS) |bi| {
        batch_ids[bi] = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
    }
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            for (0..MAX_ACTIVE_SEQS) |bi| {
                if (d.req_id == batch_ids[bi]) try batch_toks[bi].append(allocator, d.token_id);
            }
        }
    }
    var ts1: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts1);
    const ms = @as(f64, @floatFromInt((@as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec) - (@as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec))) / 1.0e6;

    const hits_after = eng.total_radix_hits;
    if (hits_after < hits_before + MAX_ACTIVE_SEQS) return error.VerificationFailed;
    var any_fail = false;
    for (0..MAX_ACTIVE_SEQS) |bi| {
        if (!std.mem.eql(u32, batch_toks[bi].items, cold_b.items)) {
            any_fail = true;
            try out.print("FAIL sched_tp_radix_parity stream {d}: cold={any} batch={any}\n", .{
                bi, cold_b.items, batch_toks[bi].items,
            });
        }
    }
    if (any_fail) return error.VerificationFailed;

    eng.clearRadixCache();
    for (0..w) |r| {
        const free_end = if (r == 0) eng.m.pager.freeBlocksRemaining(5) else eng.tp.?.models[r].pager.freeBlocksRemaining(5);
        if (free_end != free_at_start[r]) {
            try out.print("FAIL sched_tp KV block leak rank {d}: start={d} end={d}\n", .{ r, free_at_start[r], free_end });
            return error.VerificationFailed;
        }
    }

    try out.print(
        "[PASS] continuous_batch_sched_tp (tp={d} {d}x concurrent radix-hit P=256->272 gen=6): exact_parity={d}/{d} radix_hits={d} saved_tok={d} wall={d:.2} ms kv_leaks=0\n",
        .{ w, MAX_ACTIVE_SEQS, MAX_ACTIVE_SEQS * 6, MAX_ACTIVE_SEQS * 6, hits_after - hits_before, eng.total_prefill_tokens_saved, ms },
    );
}

test "ContinuousBatchEngine basic state sizes" {
    try std.testing.expectEqual(@as(usize, 8), MAX_ACTIVE_SEQS);
}

test "Speculator, DenseMode, VcnMode, and EngineConfig parsing/validation" {
    try std.testing.expectEqual(SpeculatorMode.auto, try parseSpeculatorMode("auto"));
    try std.testing.expectEqual(SpeculatorMode.none, try parseSpeculatorMode("none"));
    try std.testing.expectEqual(SpeculatorMode.dspark, try parseSpeculatorMode("dspark"));
    try std.testing.expectError(error.InvalidArgs, parseSpeculatorMode("eagle3"));

    try std.testing.expectEqual(SpeculatorKind.dspark, try parseSpeculatorKind("dspark"));
    try std.testing.expectError(error.InvalidArgs, parseSpeculatorKind("bogus"));

    try std.testing.expectEqual(DenseMode.auto, try parseDenseMode("auto"));
    try std.testing.expectEqual(DenseMode.fp16, try parseDenseMode("fp16"));
    try std.testing.expectEqual(DenseMode.w8a16, try parseDenseMode("w8a16"));
    try std.testing.expectError(error.InvalidArgs, parseDenseMode("int4"));
    try std.testing.expectEqual(abi.HIX2_DENSE_MODE_FP16, resolveDenseMode(.auto, true));
    try std.testing.expectEqual(abi.HIX2_DENSE_MODE_W8A16, resolveDenseMode(.auto, false));
    try std.testing.expectEqual(abi.HIX2_DENSE_MODE_W8A16, resolveDenseMode(.w8a16, true));

    try std.testing.expectEqual(VcnMode.auto, try parseVcnMode("auto"));
    try std.testing.expectEqual(VcnMode.off, try parseVcnMode("off"));
    try std.testing.expectError(error.InvalidArgs, parseVcnMode("on"));

    const valid = try validateEngineConfig(.{ .max_active_seqs = 16, .max_snapshots = 0, .prefill_chunk = 512, .spec_k_r = 5 });
    try std.testing.expectEqual(@as(usize, 16), valid.max_active_seqs);
    try std.testing.expectEqual(@as(usize, 0), valid.max_snapshots);
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_active_seqs = 0 }));
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_active_seqs = 65 }));
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_snapshots = 200 }));
}
