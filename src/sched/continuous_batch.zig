const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const vcn = @import("../hal/vcn.zig");
const cfg = @import("../model/inkling2/config.zig").Inkling2Config;
const decode = @import("../model/inkling2/decode.zig");
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const dspark = @import("../model/inkling2/dspark.zig");
const vision = @import("../model/vision_host.zig");
const mm = @import("../server/multimodal_decode.zig");
const api = @import("../server/openai_anthropic.zig");
const backend_mod = @import("../model/backend.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const PagerMod = @import("../model/inkling2/kv_conv_pager.zig");
const ArenaMod = @import("../mem/arena.zig");
const RadixMod = @import("../mem/radix_tree.zig");
const HazardsMod = @import("../mem/hazards.zig");
const p2p_tp = @import("p2p_tp.zig");

pub const DEFAULT_MAX_ACTIVE_SEQS: usize = 8;
pub const MAX_ACTIVE_SEQS: usize = DEFAULT_MAX_ACTIVE_SEQS;
pub const MAX_ACTIVE_SEQS_LIMIT: usize = 64;
pub const DEFAULT_MAX_SNAPSHOTS: usize = 16;
pub const MAX_SNAPSHOTS_LIMIT: usize = 128;
pub const MAX_SEQ_LEN_LIMIT: usize = 1_048_576;
pub const TokenDelta = backend_mod.TokenDelta;
pub const VIS_OUT_SLOTS: usize = 4;

pub const DenseMode = enum {
    auto,
    fp16,
    w8a16,
};

pub const MoePrefillAct = enum {
    int8,
    fp16,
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
    moe_prefill_act: MoePrefillAct = .int8,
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

pub fn parseMoePrefillAct(s: []const u8) !MoePrefillAct {
    if (std.ascii.eqlIgnoreCase(s, "int8") or std.ascii.eqlIgnoreCase(s, "a8")) return .int8;
    if (std.ascii.eqlIgnoreCase(s, "fp16") or std.ascii.eqlIgnoreCase(s, "f16") or std.ascii.eqlIgnoreCase(s, "a16")) return .fp16;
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
    if (c.max_seq_len < 128 or c.max_seq_len > MAX_SEQ_LEN_LIMIT) return error.InvalidArgs;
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
    orig_prompt_tokens: usize = 0,
    prior_generated: usize = 0,
    prefix_snap_target: usize = 0,
    next_snap_checkpoint: usize = 0,
    snap_step: usize = 0,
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
    vis_pool_slot: ?usize = null,
    vis_cursor: u32 = 0,
    vis_total: u32 = 0,
    last_taps_bf16: []u16 = &.{},

    pub fn displayPromptTokens(self: *const ActiveRequest) usize {
        return if (self.orig_prompt_tokens > 0) self.orig_prompt_tokens else self.prompt_tokens.len;
    }
};

pub const CompletedOutput = struct {
    req_id: u64,
    tokens: []u32,
    prompt_tokens: usize,
    shared_prefix_matched: usize,
    finish_reason: []const u8,
};

const SnapSlot = struct {
    used: bool = false,
    world: u32 = 1,
    last_used_seq: u64 = 0,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.SeqPrefixSnapshot = undefined,
};

const VramSnapSlot = struct {
    used: bool = false,
    world: u32 = 1,
    last_used_seq: u64 = 0,
    snaps: [abi.HIX2_TP_MAX_WORLD]prefill.VramSeqSnapshot = undefined,
};

pub const PendingQueueItem = struct {
    req_id: u64,
    prompt_tokens: []u32,
    images: []mm.DecodedImage,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    prior_generated: usize = 0,
    orig_prompt_tokens: usize = 0,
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
    vcn_pool: ?vision.VcnVisionPool = null,
    dk: ?dspark.DsparkKernels = null,
    dm: ?dspark.DsparkModel = null,

    radix: RadixMod.RadixTree,
    hazards: HazardsMod.HazardTracker,
    snaps: []SnapSlot,
    vram_snaps: []VramSnapSlot,
    snap_lru_clock: u64 = 0,
    spec_snaps: [abi.HIX2_TP_MAX_WORLD]?prefill.VramSeqSnapshot = @splat(null),
    vis_pool_arena: ?ArenaMod.VramArena = null,
    vis_out_slots: [VIS_OUT_SLOTS]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 }),
    vis_out_used: [VIS_OUT_SLOTS]bool = @splat(false),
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
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    spec_k_r: u32 = 3,
    spec_ema: f32 = 0.6,
    dspark_sched: dspark.AdaptiveDsparkSchedule = .{ .max_draft = 6, .ema_accept = 0.72 },
    enable_dspark: bool = true,
    enable_megakernel: bool = true,
    prng_state: u64 = 0x9E37_79B9_7F4A_7C15,
    default_eos_ids: [4]u32 = .{ 0, 0, 0, 0 },
    default_eos_count: u8 = 0,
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

    fn initVisOutPool(
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        vm_opt: ?vision.VisionModel,
    ) !struct {
        arena: ?ArenaMod.VramArena,
        slices: [VIS_OUT_SLOTS]ArenaMod.VramSlice,
    } {
        var slices: [VIS_OUT_SLOTS]ArenaMod.VramSlice = @splat(.{ .va = 0, .offset = 0, .size = 0 });
        const vm = vm_opt orelse return .{ .arena = null, .slices = slices };
        const cell_dim: usize = @max(@as(usize, vm.cfg.out_dim), cfg.hidden_size);
        const slot_bytes = @as(usize, vm.max_cells) * cell_dim * @sizeOf(u16);
        var arena = try ArenaMod.VramArena.init(device, 0, VIS_OUT_SLOTS * slot_bytes + VIS_OUT_SLOTS * 256, kind);
        errdefer arena.deinit(device);
        for (0..VIS_OUT_SLOTS) |i| {
            slices[i] = try arena.alloc(slot_bytes, 64);
        }
        return .{ .arena = arena, .slices = slices };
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
            .blocks_per_visit = 256,
            .max_seq_len = 2048,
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

        var m = try decode.MegaModel.initMultiSeqEx(allocator, device, mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, ec.moe_prefill_act == .fp16);
        errdefer m.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &m, ec.max_active_seqs);
        errdefer b_ws.deinit(device);

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        var vcn_pool_opt: ?vision.VcnVisionPool = null;
        var vis_pool = try initVisOutPool(device, mem_kind, null);
        errdefer {
            if (vis_pool.arena) |*va| va.deinit(device);
            if (vcn_pool_opt) |*vp| vp.deinit(null, q1_opt);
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
            vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
            vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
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
            .vcn_pool = vcn_pool_opt,
            .vis_pool_arena = vis_pool.arena,
            .vis_out_slots = vis_pool.slices,
            .radix = RadixMod.RadixTree.initWithLayers(allocator, &PagerMod.FULL_VISIT_INDICES),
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

        var m = try decode.MegaModel.initFromPackEx(allocator, device, mem_kind, pack_path, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, ec.moe_prefill_act == .fp16);
        errdefer m.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &m, ec.max_active_seqs);
        errdefer b_ws.deinit(device);

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        var vcn_pool_opt: ?vision.VcnVisionPool = null;
        var dm_opt: ?dspark.DsparkModel = null;
        var vis_pool = try initVisOutPool(device, mem_kind, null);
        errdefer {
            if (vis_pool.arena) |*va| va.deinit(device);
            if (dm_opt) |*dv| dv.deinit();
            if (vcn_pool_opt) |*vp| vp.deinit(null, q1_opt);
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
                vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
                vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
            }
            if (dk_opt != null and ec.speculator_mode != .none and (flags & 2) != 0) {
                const hot_res = try dspark.resolveDraftVocabIds(allocator, io, &stream, draft_vocab_path, @intCast(stream.header.meta.vocab_size));
                const hot_ids: ?[]u32 = hot_res.ids;
                defer if (hot_ids) |hi| allocator.free(hi);
                dm_opt = try dspark.DsparkModel.initFromPack(
                    allocator,
                    device,
                    mem_kind,
                    &stream,
                    m.embed_table_va,
                    m.embed_norm_w_va,
                    m.lm_head_w_va,
                    hot_ids,
                    @min(ec.max_active_seqs, 8),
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
            .vcn_pool = vcn_pool_opt,
            .vis_pool_arena = vis_pool.arena,
            .vis_out_slots = vis_pool.slices,
            .dk = dk_opt,
            .dm = dm_opt,
            .radix = RadixMod.RadixTree.initWithLayers(allocator, &PagerMod.FULL_VISIT_INDICES),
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

        const prefill_fp16 = (ec.moe_prefill_act == .fp16);
        var m0 = if (pack_path) |pfp|
            try decode.MegaModel.initFromPackShardedEx(allocator, device, 0, mem_kind, pfp, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, @intCast(w), 0, tp_grp.state_vas[0], prefill_fp16)
        else
            try decode.MegaModel.initShardedEx(allocator, device, 0, mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, @intCast(w), 0, tp_grp.state_vas[0], prefill_fp16);
        errdefer m0.deinit();
        try m0.resetAllSeqsForKvMode(ec.kv_mode);

        var p_ws0 = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &m0);
        errdefer p_ws0.deinit(device);

        var b_ws0 = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &m0, ec.max_active_seqs);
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
                try decode.MegaModel.initFromPackShardedEx(allocator, device, @intCast(r), mem_kind, pfp, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, false, @intCast(w), @intCast(r), tp_grp.state_vas[r], prefill_fp16)
            else
                try decode.MegaModel.initShardedEx(allocator, device, @intCast(r), mem_kind, ec.kv_mode, ec.max_active_seqs, ec.blocks_per_visit, ec.max_seq_len, @intCast(w), @intCast(r), tp_grp.state_vas[r], prefill_fp16);
            m_init = r + 1;
            try tp.models[r].resetAllSeqsForKvMode(ec.kv_mode);

            tp.workspaces[r] = try prefill.PrefillWorkspace.init(device, mem_kind, ec.prefill_chunk, &tp.models[r]);
            ws_init = r + 1;

            tp.b_workspaces[r] = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &tp.models[r], ec.max_active_seqs);
            bws_init = r + 1;

            tp.radices[r] = RadixMod.RadixTree.initWithLayers(allocator, &PagerMod.FULL_VISIT_INDICES);
            rad_init = r + 1;
        }

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        var vcn_pool_opt: ?vision.VcnVisionPool = null;
        var dm_opt: ?dspark.DsparkModel = null;
        var vis_pool = try initVisOutPool(device, mem_kind, null);
        errdefer {
            if (vis_pool.arena) |*va| va.deinit(device);
            if (dm_opt) |*dv| dv.deinit();
            if (vcn_pool_opt) |*vp| vp.deinit(null, q1_opt);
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
                    vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
                    vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
                }
                if (dk_opt != null and ec.speculator_mode != .none and (flags & 2) != 0) {
                    const hot_res = try dspark.resolveDraftVocabIds(allocator, io, &stream, draft_vocab_path, @intCast(stream.header.meta.vocab_size));
                    const hot_ids: ?[]u32 = hot_res.ids;
                    defer if (hot_ids) |hi| allocator.free(hi);
                    dm_opt = try dspark.DsparkModel.initFromPack(
                        allocator,
                        device,
                        mem_kind,
                        &stream,
                        m0.embed_table_va,
                        m0.embed_norm_w_va,
                        0,
                        hot_ids,
                        @min(ec.max_active_seqs, 8),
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
                vcn_pool_opt = try vision.VcnVisionPool.init(device, 0);
                vis_pool = try initVisOutPool(device, mem_kind, vm_opt);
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
            .vcn_pool = vcn_pool_opt,
            .vis_pool_arena = vis_pool.arena,
            .vis_out_slots = vis_pool.slices,
            .dk = dk_opt,
            .dm = dm_opt,
            .radix = RadixMod.RadixTree.initWithLayers(allocator, &PagerMod.FULL_VISIT_INDICES),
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
        if (self.vis_pool_arena) |*va| {
            va.deinit(self.device);
            self.vis_pool_arena = null;
        }
        if (self.vcn_pool) |*vp| {
            vp.deinit(if (self.vcn_ctx) |*vc| vc else null, self.q1);
            self.vcn_pool = null;
        }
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
        _ = self.radix.clearAll(self.m.pager.kvPager());
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                _ = tp.radices[r].clearAll(tp.models[r].pager.kvPager());
            }
        }
        for (self.snaps) |*ss| {
            if (ss.used) {
                for (0..ss.world) |r| {
                    ss.snaps[r].deinit(self.allocator);
                }
                ss.used = false;
            }
            ss.last_used_seq = 0;
        }
        for (self.vram_snaps) |*vs| {
            if (vs.used) {
                for (0..vs.world) |r| {
                    vs.snaps[r].deinit(self.device);
                }
                vs.used = false;
            }
            vs.last_used_seq = 0;
        }
        self.snap_lru_clock = 0;
    }

    pub fn setEosTokens(self: *ContinuousBatchEngine, ids: []const u32) void {
        self.default_eos_count = 0;
        for (ids) |id| {
            var dup = false;
            for (self.default_eos_ids[0..self.default_eos_count]) |ex| {
                if (ex == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and self.default_eos_count < self.default_eos_ids.len) {
                self.default_eos_ids[self.default_eos_count] = id;
                self.default_eos_count += 1;
            }
        }
    }

    pub fn isEosToken(self: *const ContinuousBatchEngine, sl: *const ActiveRequest, tok: u32) bool {
        if (sl.eos_token_id) |eid| {
            if (tok == eid) return true;
        }
        for (self.default_eos_ids[0..self.default_eos_count]) |eid| {
            if (tok == eid) return true;
        }
        return false;
    }

    pub fn modelInfo(self: *const ContinuousBatchEngine) backend_mod.ModelInfo {
        return .{
            .arch = .inkling2_loop,
            .quant_format = .hi2_v4_1,
            .chat_template = .inkling2,
            .vocab_size = self.m.vocab_size,
            .max_seq_len = self.m.pager.max_seq_len,
            .is_real_weights = self.m.is_real_weights,
            .eos_token_ids = self.default_eos_ids,
            .eos_token_count = self.default_eos_count,
            .image_token_id = cfg.image_token_id,
        };
    }

    fn vtableEnqueue(
        ptr: *anyopaque,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) anyerror!u64 {
        const self: *ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.enqueue(prompt_tokens, images, sampling, eos_token_id);
    }

    fn vtableCancelRequest(ptr: *anyopaque, req_id: u64) bool {
        const self: *ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.cancelRequest(req_id);
    }

    fn vtableStep(ptr: *anyopaque) anyerror!bool {
        const self: *ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.step();
    }

    fn vtableTakeDeltas(ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta {
        const self: *ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.takeDeltas(allocator);
    }

    fn vtableHasActiveWork(ptr: *const anyopaque) bool {
        const self: *const ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.hasActiveWork();
    }

    fn vtableSnapshotMetrics(ptr: *const anyopaque) api.EngineMetricsSnapshot {
        const self: *const ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.snapshotMetrics();
    }

    fn vtableModelInfo(ptr: *const anyopaque) backend_mod.ModelInfo {
        const self: *const ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn vtableClearRadixCache(ptr: *anyopaque) void {
        const self: *ContinuousBatchEngine = @ptrCast(@alignCast(ptr));
        self.clearRadixCache();
    }

    const BACKEND_VTABLE = backend_mod.EngineBackend.VTable{
        .enqueue = vtableEnqueue,
        .cancelRequest = vtableCancelRequest,
        .step = vtableStep,
        .takeDeltas = vtableTakeDeltas,
        .hasActiveWork = vtableHasActiveWork,
        .snapshotMetrics = vtableSnapshotMetrics,
        .modelInfo = vtableModelInfo,
        .clearRadixCache = vtableClearRadixCache,
    };

    pub fn backend(self: *ContinuousBatchEngine) backend_mod.EngineBackend {
        return .{ .ptr = self, .vtable = &BACKEND_VTABLE };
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

    fn releaseSlotVisPool(self: *ContinuousBatchEngine, sl: *ActiveRequest) void {
        if (sl.vis_pool_slot) |vp| {
            if (vp < VIS_OUT_SLOTS) self.vis_out_used[vp] = false;
            sl.vis_pool_slot = null;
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
                self.releaseSlotVisPool(sl);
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
            .total_preemptions = self.total_preemptions,
            .total_radix_evictions = self.total_radix_evictions,
            .total_ragged_steps = self.total_ragged_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    fn touchSnapSlot(self: *ContinuousBatchEngine, ss_idx: u32) void {
        self.snap_lru_clock += 1;
        if (self.useVramSnaps()) {
            if (ss_idx < self.vram_snaps.len and self.vram_snaps[ss_idx].used) {
                self.vram_snaps[ss_idx].last_used_seq = self.snap_lru_clock;
            }
        } else {
            if (ss_idx < self.snaps.len and self.snaps[ss_idx].used) {
                self.snaps[ss_idx].last_used_seq = self.snap_lru_clock;
            }
        }
    }

    fn freeSnapSlotAllRanks(self: *ContinuousBatchEngine, ss_idx: u32) void {
        self.radix.detachSnapshotSlot(ss_idx);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| tp.radices[r].detachSnapshotSlot(ss_idx);
        }
        if (self.useVramSnaps()) {
            if (ss_idx < self.vram_snaps.len and self.vram_snaps[ss_idx].used) {
                const vs = &self.vram_snaps[ss_idx];
                for (0..vs.world) |r| vs.snaps[r].deinit(self.device);
                vs.used = false;
                vs.last_used_seq = 0;
            }
        } else {
            if (ss_idx < self.snaps.len and self.snaps[ss_idx].used) {
                const ss = &self.snaps[ss_idx];
                for (0..ss.world) |r| ss.snaps[r].deinit(self.allocator);
                ss.used = false;
                ss.last_used_seq = 0;
            }
        }
    }

    fn allocOrRecycleSnapSlot(self: *ContinuousBatchEngine) ?u32 {
        if (self.useVramSnaps()) {
            if (self.vram_snaps.len == 0) return null;
            var lru_idx: usize = 0;
            var min_clk: u64 = std.math.maxInt(u64);
            for (self.vram_snaps, 0..) |*vs, idx| {
                if (!vs.used) return @intCast(idx);
                if (vs.last_used_seq < min_clk) {
                    min_clk = vs.last_used_seq;
                    lru_idx = idx;
                }
            }
            self.freeSnapSlotAllRanks(@intCast(lru_idx));
            return @intCast(lru_idx);
        } else {
            if (self.snaps.len == 0) return null;
            var lru_idx: usize = 0;
            var min_clk: u64 = std.math.maxInt(u64);
            for (self.snaps, 0..) |*ss, idx| {
                if (!ss.used) return @intCast(idx);
                if (ss.last_used_seq < min_clk) {
                    min_clk = ss.last_used_seq;
                    lru_idx = idx;
                }
            }
            self.freeSnapSlotAllRanks(@intCast(lru_idx));
            return @intCast(lru_idx);
        }
    }

    fn evictRadixLruAllRanks(self: *ContinuousBatchEngine, min_blocks_needed: usize) usize {
        if (min_blocks_needed == 0) return 0;
        var rel_snaps = std.ArrayList(u32).empty;
        defer rel_snaps.deinit(self.allocator);
        const freed_blocks = self.radix.evictLruWithSnaps(self.m.pager.kvPager(), min_blocks_needed, &rel_snaps, self.allocator);
        if (freed_blocks > 0) {
            if (self.tp) |*tp| {
                const w: usize = @intCast(tp.world);
                for (1..w) |r| {
                    _ = tp.radices[r].evictLru(tp.models[r].pager.kvPager(), freed_blocks);
                }
            }
            for (rel_snaps.items) |ss_idx| {
                self.freeSnapSlotAllRanks(ss_idx);
            }
            self.total_radix_evictions += freed_blocks;
        }
        return freed_blocks;
    }

    fn preemptSlot(self: *ContinuousBatchEngine, slot_idx: usize) !void {
        var sl = &self.slots[slot_idx];
        if (!sl.in_use) return;
        self.stopAllPersistentWorkers();

        const gen_len = sl.generated.items.len;
        const orig_p = sl.displayPromptTokens();
        const combined = try self.allocator.alloc(u32, sl.prompt_tokens.len + gen_len);
        errdefer self.allocator.free(combined);
        @memcpy(combined[0..sl.prompt_tokens.len], sl.prompt_tokens);
        if (gen_len > 0) {
            @memcpy(combined[sl.prompt_tokens.len..], sl.generated.items);
        }

        var next_samp = sl.sampling;
        if (gen_len < next_samp.max_tokens) {
            next_samp.max_tokens -= @intCast(gen_len);
        } else {
            next_samp.max_tokens = 1;
        }

        const item = PendingQueueItem{
            .req_id = sl.req_id,
            .prompt_tokens = combined,
            .images = try self.allocator.alloc(mm.DecodedImage, 0),
            .sampling = next_samp,
            .eos_token_id = sl.eos_token_id,
            .prior_generated = sl.prior_generated + gen_len,
            .orig_prompt_tokens = orig_p,
        };
        try self.waiting.insert(self.allocator, 0, item);

        self.m.pager.freeSequence(slot_idx);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| tp.models[r].pager.freeSequence(slot_idx);
        }
        self.allocator.free(sl.prompt_tokens);
        if (sl.last_taps_bf16.len > 0) self.allocator.free(sl.last_taps_bf16);
        sl.generated.deinit(self.allocator);
        self.releaseSlotVisPool(sl);
        sl.* = .{};
        self.total_preemptions += 1;
    }

    fn activeSlotCount(self: *const ContinuousBatchEngine) usize {
        var n: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) n += 1;
        }
        return n;
    }

    fn reservedPrefillBlocks(self: *const ContinuousBatchEngine) usize {
        var res: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.phase == .needs_prefill and sl.prompt_tokens.len > sl.prefill_cursor) {
                const rem = sl.prompt_tokens.len - sl.prefill_cursor;
                res += (rem + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            }
        }
        return res;
    }

    fn ensureKvBudgetWithPreempt(self: *ContinuousBatchEngine, min_free_blocks: usize, exclude_slot: ?usize) !bool {
        var free_now = self.m.pager.freeBlocksRemaining(5);
        if (free_now >= min_free_blocks) return true;

        _ = self.evictRadixLruAllRanks(min_free_blocks - free_now);
        free_now = self.m.pager.freeBlocksRemaining(5);
        if (free_now >= min_free_blocks) return true;

        while (free_now < min_free_blocks) {
            var victim: ?usize = null;
            // Prefer preempting the lowest-priority decoding slot (no vision lock, most tail position), else text prefill.
            var i: usize = self.slots.len;
            while (i > 0) {
                i -= 1;
                if (exclude_slot != null and exclude_slot.? == i) continue;
                const sl = &self.slots[i];
                if (!sl.in_use or sl.vis_pool_slot != null) continue;
                if (sl.phase == .decoding) {
                    victim = i;
                    break;
                }
                if (victim == null) victim = i;
            }
            const v_idx = victim orelse return false;
            try self.preemptSlot(v_idx);
            _ = self.evictRadixLruAllRanks(min_free_blocks -| self.m.pager.freeBlocksRemaining(5));
            free_now = self.m.pager.freeBlocksRemaining(5);
        }
        return true;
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
        self.snap_lru_clock += 1;
        if (self.useVramSnaps()) {
            if (ss_idx >= self.vram_snaps.len) return;
            var vs = VramSnapSlot{ .used = true, .world = @intCast(w), .last_used_seq = self.snap_lru_clock };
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
            var cs = SnapSlot{ .used = true, .world = @intCast(w), .last_used_seq = self.snap_lru_clock };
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
            self.touchSnapSlot(ss_idx);
            return true;
        } else {
            if (ss_idx >= self.snaps.len) return false;
            const cs = &self.snaps[ss_idx];
            if (!cs.used or cs.world != w or matched_tokens > cfg.sliding_window_size) return false;
            for (0..w) |r| {
                const m: *decode.MegaModel = if (r == 0) &self.m else &self.tp.?.models[r];
                try cs.snaps[r].restoreToSeq(m, seq_idx);
            }
            self.touchSnapSlot(ss_idx);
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

    fn admitSingleItem(
        self: *ContinuousBatchEngine,
        s_idx: usize,
        item: *PendingQueueItem,
        vis_slot: ?usize,
        n_vis_cells: u32,
    ) !void {
        try self.zeroSeqConvStates(s_idx);

        var start_pos: usize = 0;
        const match = try self.radix.bindPrefixToSeq(self.m.pager.kvPager(), s_idx, item.prompt_tokens);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                const m_r = try tp.radices[r].bindPrefixToSeq(tp.models[r].pager.kvPager(), s_idx, item.prompt_tokens);
                std.debug.assert(m_r.matched_tokens == match.matched_tokens and m_r.snapshot_slot == match.snapshot_slot);
            }
        }
        // Partial-prefix restoration from deepest snapshot checkpoint <= min(matched, len - 1)
        const max_resumable = @min(match.matched_tokens, item.prompt_tokens.len - 1);
        if (match.snapshot_slot) |ss| {
            if (match.snapshot_tokens > 0 and match.snapshot_tokens <= max_resumable) {
                if (try self.restorePrefixSnapToSeq(ss, match.snapshot_tokens, s_idx)) {
                    start_pos = match.snapshot_tokens;
                    if (match.matched_tokens > start_pos) {
                        self.m.pager.truncateSequence(s_idx, start_pos);
                        if (self.tp) |*tp| {
                            const w: usize = @intCast(tp.world);
                            for (1..w) |r| tp.models[r].pager.truncateSequence(s_idx, start_pos);
                        }
                    }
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
        const capped_target = @min(max_blk_prefix, snap_cap);
        var snap_target: usize = 0;
        var next_cp: usize = 0;
        var snap_step: usize = 0;
        // Support both Turn 1 and multi-turn Turn 2+ snapshotting + intermediate checkpoints on long prompts
        if (capped_target >= start_pos + RadixMod.BLOCK_SIZE) {
            snap_target = capped_target;
            const raw_step = @max(self.prefill_chunk, RadixMod.BLOCK_SIZE * 2);
            snap_step = @max(RadixMod.BLOCK_SIZE, (raw_step / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE);
            next_cp = @min(snap_target, ((start_pos + snap_step) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE);
            if (next_cp <= start_pos) next_cp = @min(snap_target, start_pos + RadixMod.BLOCK_SIZE);
        }

        self.slots[s_idx] = .{
            .in_use = true,
            .req_id = item.req_id,
            .phase = .needs_prefill,
            .prompt_tokens = item.prompt_tokens,
            .orig_prompt_tokens = item.orig_prompt_tokens,
            .prior_generated = item.prior_generated,
            .prefix_snap_target = snap_target,
            .next_snap_checkpoint = next_cp,
            .snap_step = snap_step,
            .prefill_cursor = start_pos,
            .seq_pos = @intCast(start_pos),
            .last_tok = 0,
            .max_new_tokens = item.sampling.max_tokens,
            .generated = std.ArrayList(u32).empty,
            .sampling = item.sampling,
            .shared_prefix_len = start_pos,
            .eos_token_id = item.eos_token_id,
            .has_vision = (n_vis_cells > 0 and vis_slot != null),
            .vis_pool_slot = vis_slot,
            .vis_cursor = 0,
            .vis_total = n_vis_cells,
        };
    }

    fn admitVisionBatch(self: *ContinuousBatchEngine, slot_indices: []const usize, vis_slots: []const usize) !void {
        const batch_n = slot_indices.len;
        if (batch_n == 0) return;

        const vk = self.vit_k orelse return;
        const vm = &(self.vm orelse return);
        const q1 = self.q1 orelse return;
        const q1_sig = &(self.q1_sig orelse return);

        var all_imgs = std.ArrayList(mm.DecodedImage).empty;
        defer all_imgs.deinit(self.allocator);
        var req_img_cnt: [VIS_OUT_SLOTS]usize = @splat(0);
        var req_cells: [VIS_OUT_SLOTS]u32 = @splat(0);

        for (0..batch_n) |bi| {
            const imgs = self.waiting.items[bi].images;
            req_img_cnt[bi] = imgs.len;
            for (imgs) |im| {
                const rows: u32 = (im.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                const cols: u32 = (im.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                req_cells[bi] += rows * cols;
                try all_imgs.append(self.allocator, im);
            }
        }

        const grids = try self.allocator.alloc([2]u32, all_imgs.items.len);
        defer self.allocator.free(grids);
        for (all_imgs.items, 0..) |im, i| {
            grids[i] = .{
                (im.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL,
                (im.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL,
            };
        }
        var plan = try vision.VisionPlan.build(self.allocator, grids);
        defer plan.deinit();

        self.stopAllPersistentWorkers();
        if (vk.rgb_to_cells != null and vk.nv12_to_cells != null) {
            try vm.uploadPlanTables(&plan);
            var pool = &(self.vcn_pool orelse return error.Unsupported);
            const vctx_ptr: ?*vcn.VcnContext = if (self.vcn_ctx) |*vc| vc else null;
            self.total_vcn_decodes += try pool.ingestImagesAsync(vctx_ptr, vm, q1, vk, all_imgs.items, grids);
            try vm.encodeDeviceAsync(q1, vk, &plan, null);
        } else {
            var prep = try mm.preprocessImages(self.allocator, all_imgs.items);
            defer prep.deinit();
            try vm.encodeAsync(q1, vk, prep.pixels_f16, &plan, null);
        }

        const out_dim: usize = @intCast(vm.cfg.out_dim);
        const copy_k = self.p3_k.copy_bytes_u32;
        var cell_off: u32 = 0;
        for (0..batch_n) |bi| {
            const bytes = @as(usize, req_cells[bi]) * out_dim * @sizeOf(u16);
            if (copy_k) |ck| {
                const n_u32: u32 = @intCast(bytes / 4);
                const blocks: u32 = @max(@as(u32, 1), (n_u32 + 255) / 256);
                const src_va = vm.out_va + @as(u64, cell_off) * out_dim * @sizeOf(u16);
                const dst_va = self.vis_out_slots[vis_slots[bi]].va;
                const args = abi.Hix2CopyBytesU32Args{ .src_va = src_va, .dst_va = dst_va, .count_u32 = n_u32, .pad = 0 };
                try self.device.submitKernel(q1, ck, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), if (bi + 1 == batch_n) q1_sig else null);
            } else if (bi + 1 == batch_n) {
                try self.device.submitBarrier(q1, &.{}, q1_sig);
            }
            cell_off += req_cells[bi];
        }
        try self.device.submitBarrier(self.q, &.{q1_sig.*}, null);
        if (copy_k == null) {
            const host_tmp = try self.allocator.alloc(u8, @as(usize, cell_off) * out_dim * @sizeOf(u16));
            defer self.allocator.free(host_tmp);
            try vm.arena.copyOut(self.device, host_tmp, .{ .va = vm.out_va, .offset = @intCast(vm.out_va - vm.arena.buf.va), .size = host_tmp.len });
            var byte_off: usize = 0;
            for (0..batch_n) |bi| {
                const bytes = @as(usize, req_cells[bi]) * out_dim * @sizeOf(u16);
                try self.device.copyH2D(self.vis_pool_arena.?.buf, self.vis_out_slots[vis_slots[bi]].offset, host_tmp[byte_off .. byte_off + bytes]);
                byte_off += bytes;
            }
        }
        self.total_vision_calls += 1;

        for (0..batch_n) |bi| {
            var item = self.waiting.orderedRemove(0);
            defer {
                for (item.images) |*im| im.deinit();
                self.allocator.free(item.images);
            }
            self.vis_out_used[vis_slots[bi]] = true;
            try self.admitSingleItem(slot_indices[bi], &item, vis_slots[bi], req_cells[bi]);
        }
    }

    fn admitWaiting(self: *ContinuousBatchEngine) !void {
        while (self.waiting.items.len > 0) {
            if (self.waiting.items[0].images.len > 0 and self.vm != null and self.vit_k != null) {
                const vm = &(self.vm.?);
                var cand_slots: [VIS_OUT_SLOTS]usize = undefined;
                var cand_vslots: [VIS_OUT_SLOTS]usize = undefined;
                var batch_n: usize = 0;
                var tot_cells: u32 = 0;
                var tot_imgs: u32 = 0;

                var free_s_mask = try self.allocator.alloc(bool, self.slots.len);
                defer self.allocator.free(free_s_mask);
                for (self.slots, 0..) |sl, i| free_s_mask[i] = !sl.in_use;
                var free_v_mask = self.vis_out_used;
                var planned_blks: usize = self.reservedPrefillBlocks();

                for (self.waiting.items) |wi| {
                    if (wi.images.len == 0 or batch_n >= VIS_OUT_SLOTS) break;
                    var req_c: u32 = 0;
                    for (wi.images) |im| {
                        const r: u32 = (im.height + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                        const c: u32 = (im.width + abi.HIX2_VIT_CELL - 1) / abi.HIX2_VIT_CELL;
                        req_c += r * c;
                    }
                    if (tot_cells + req_c > vm.max_cells or tot_imgs + wi.images.len > vm.max_images) break;
                    const min_blk = @max(@as(usize, 4), (wi.prompt_tokens.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE);
                    var eff_free = self.m.pager.freeBlocksRemaining(5) -| planned_blks;
                    if (eff_free < min_blk) {
                        _ = self.evictRadixLruAllRanks(min_blk - eff_free);
                        eff_free = self.m.pager.freeBlocksRemaining(5) -| planned_blks;
                    }
                    if (eff_free < min_blk and (self.activeSlotCount() > 0 or batch_n > 0)) break;

                    var s_pick: ?usize = null;
                    for (free_s_mask, 0..) |is_free, si| {
                        if (is_free) {
                            s_pick = si;
                            free_s_mask[si] = false;
                            break;
                        }
                    }
                    var v_pick: ?usize = null;
                    for (free_v_mask, 0..) |used, vi| {
                        if (!used) {
                            v_pick = vi;
                            free_v_mask[vi] = true;
                            break;
                        }
                    }
                    if (s_pick == null or v_pick == null) break;
                    cand_slots[batch_n] = s_pick.?;
                    cand_vslots[batch_n] = v_pick.?;
                    tot_cells += req_c;
                    tot_imgs += @intCast(wi.images.len);
                    planned_blks += min_blk;
                    batch_n += 1;
                }
                if (batch_n == 0) break;
                try self.admitVisionBatch(cand_slots[0..batch_n], cand_vslots[0..batch_n]);
                continue;
            }

            var free_slot: ?usize = null;
            for (self.slots, 0..) |sl, i| {
                if (!sl.in_use) {
                    free_slot = i;
                    break;
                }
            }
            const s_idx = free_slot orelse break;
            const peek_blks = @max(@as(usize, 2), (self.waiting.items[0].prompt_tokens.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE);
            const res_blks = self.reservedPrefillBlocks();
            var eff_free = self.m.pager.freeBlocksRemaining(5) -| res_blks;
            if (eff_free < peek_blks) {
                _ = self.evictRadixLruAllRanks(peek_blks - eff_free);
                eff_free = self.m.pager.freeBlocksRemaining(5) -| res_blks;
            }
            if (eff_free < peek_blks and self.activeSlotCount() > 0) break;

            var item = self.waiting.orderedRemove(0);
            defer {
                for (item.images) |*im| im.deinit();
                self.allocator.free(item.images);
            }
            try self.admitSingleItem(s_idx, &item, null, 0);
        }
    }

    fn sampleFromLogits(self: *ContinuousBatchEngine, logits_in: []const f32, p: api.SamplingParams, already_softcapped: bool) u32 {
        const softcap: f32 = if (already_softcapped) 0.0 else decode.SOFTCAP;
        const u: f64 = if (p.temperature <= 0.0) 0.0 else util.sampling.nextPrngU01(&self.prng_state, p.seed);
        return util.sampling.sampleFromLogits(logits_in, p, softcap, u);
    }

    fn recordCompletedRequest(self: *ContinuousBatchEngine, slot_idx: usize, tok: u32) !void {
        var sl = &self.slots[slot_idx];
        try sl.generated.append(self.allocator, tok);
        const hit_eos = self.isEosToken(sl, tok);
        const done = hit_eos or (sl.generated.items.len >= sl.max_new_tokens);
        const fr: []const u8 = if (hit_eos) "stop" else if (done) "length" else "";

        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = done,
            .finish_reason = fr,
            .prompt_tokens = sl.displayPromptTokens(),
            .completion_tokens = sl.prior_generated + sl.generated.items.len,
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
            self.releaseSlotVisPool(sl);
            sl.generated.deinit(self.allocator);
            sl.in_use = false;
            self.total_requests_completed += 1;
        }
    }

    const ExecHandles = struct {
        w: usize,
        m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined,
        p_ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*prefill.PrefillWorkspace = undefined,
        b_ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*batched_decode.BatchedDecodeWorkspace = undefined,
        r_scratches: [abi.HIX2_TP_MAX_WORLD]prefill.RaggedDecodeScratch = undefined,
        queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
        sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
        kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined,
        b_kernels: [abi.HIX2_TP_MAX_WORLD]batched_decode.BatchedDecodeKernels = undefined,
        r_kernels: [abi.HIX2_TP_MAX_WORLD]prefill.RaggedDecodeKernels = undefined,
    };

    fn gatherExecHandles(self: *ContinuousBatchEngine, need_ragged: bool) !ExecHandles {
        const w: usize = if (self.tp) |*tp| @intCast(tp.world) else 1;
        var h = ExecHandles{ .w = w };
        h.m_ptrs[0] = &self.m;
        h.p_ws_ptrs[0] = &self.p_ws;
        h.b_ws_ptrs[0] = &self.b_ws;
        h.r_scratches[0] = self.b_ws.asRaggedScratch();
        h.queues[0] = self.q;
        h.sigs[0] = self.sig;
        h.kernels[0] = self.p3_k;
        h.b_kernels[0] = self.bk;
        if (need_ragged) h.r_kernels[0] = try batched_decode.asRaggedKernels(self.bk);
        if (self.tp) |*tp| {
            for (1..w) |r| {
                h.m_ptrs[r] = &tp.models[r];
                h.p_ws_ptrs[r] = &tp.workspaces[r];
                h.b_ws_ptrs[r] = &tp.b_workspaces[r];
                h.r_scratches[r] = tp.b_workspaces[r].asRaggedScratch();
                h.queues[r] = tp.queues[r];
                h.sigs[r] = tp.sigs[r];
                h.kernels[r] = tp.kernels[r];
                h.b_kernels[r] = tp.b_kernels[r];
                if (need_ragged) h.r_kernels[r] = try batched_decode.asRaggedKernels(tp.b_kernels[r]);
            }
        }
        return h;
    }

    fn commitExecSignals(self: *ContinuousBatchEngine, h: *const ExecHandles) !void {
        self.sig = h.sigs[0];
        if (self.tp) |*tp| {
            for (1..h.w) |r| tp.sigs[r] = h.sigs[r];
            try tp.group.checkAbort();
        }
    }

    fn ensureSeqRangeAllRanks(self: *ContinuousBatchEngine, si: usize, start_pos: usize, len: usize) !void {
        const prev_end = @max(@as(usize, self.slots[si].seq_pos), self.slots[si].prefill_cursor);
        const end_blk = (start_pos + len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
        const prev_blk = prev_end / RadixMod.BLOCK_SIZE;
        const need_blks = @max(@as(usize, 2), end_blk -| prev_blk);
        var attempts: usize = 0;
        while (true) : (attempts += 1) {
            if (!try self.ensureKvBudgetWithPreempt(need_blks, si)) return error.OutOfMemory;
            const ok = blk: {
                self.m.pager.ensureRangeAllVisits(si, start_pos, len) catch |err| {
                    if (err != error.OutOfMemory) return err;
                    self.m.pager.truncateSequence(si, prev_end);
                    break :blk false;
                };
                if (self.tp) |*tp| {
                    const w: usize = @intCast(tp.world);
                    for (1..w) |r| {
                        tp.models[r].pager.ensureRangeAllVisits(si, start_pos, len) catch |err| {
                            if (err != error.OutOfMemory) return err;
                            self.m.pager.truncateSequence(si, prev_end);
                            for (1..r + 1) |rr| tp.models[rr].pager.truncateSequence(si, prev_end);
                            break :blk false;
                        };
                    }
                }
                break :blk true;
            };
            if (ok) return;
            if (attempts >= self.slots.len + 2) return error.OutOfMemory;
            const cur_free = self.m.pager.freeBlocksRemaining(5);
            if (!try self.ensureKvBudgetWithPreempt(cur_free + need_blks, si)) return error.OutOfMemory;
        }
    }

    fn syncAllPagerTables(self: *ContinuousBatchEngine) !void {
        try self.m.pager.syncTablesToDevice(self.device, &self.m.arena);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                try tp.models[r].pager.syncTablesToDevice(self.device, &tp.models[r].arena);
            }
        }
    }

    fn savePrefillCheckpointIfReached(self: *ContinuousBatchEngine, si: usize) !void {
        var sl = &self.slots[si];
        if (sl.next_snap_checkpoint == 0 or sl.prefill_cursor != sl.next_snap_checkpoint) return;
        const cp_len = sl.next_snap_checkpoint;
        const ss_opt = self.allocOrRecycleSnapSlot();
        if (ss_opt) |ss_idx| {
            try self.savePrefixSnapToSlot(si, cp_len, ss_idx);
        }
        _ = try self.radix.insertFromSeq(self.m.pager.kvPager(), si, sl.prompt_tokens[0..cp_len], ss_opt);
        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            for (1..w) |r| {
                _ = try tp.radices[r].insertFromSeq(tp.models[r].pager.kvPager(), si, sl.prompt_tokens[0..cp_len], ss_opt);
            }
        }
        sl.shared_prefix_len = cp_len;
        if (sl.prefix_snap_target > cp_len and sl.snap_step > 0) {
            const nxt = ((cp_len + sl.snap_step) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
            sl.next_snap_checkpoint = if (nxt > cp_len) @min(sl.prefix_snap_target, nxt) else sl.prefix_snap_target;
        } else {
            sl.next_snap_checkpoint = 0;
        }
    }

    fn finishPrefillSlot(self: *ContinuousBatchEngine, si: usize, first_tok: u32, want_taps: bool) !void {
        var sl = &self.slots[si];
        self.releaseSlotVisPool(sl);
        if (want_taps and sl.last_taps_bf16.len == decode.NUM_TAPS * cfg.hidden_size) {
            var dm = &(self.dm.?);
            if (self.dk) |dk| {
                const last_p = [1]u32{@intCast(sl.seq_pos - 1)};
                try dm.precomputeContextKv(self.q, &self.sig, dk, sl.last_taps_bf16, &last_p, si);
            }
        }
        sl.last_tok = first_tok;
        sl.phase = .decoding;
        try self.recordCompletedRequest(si, first_tok);
    }

    fn preparePrefillVisChunk(
        self: *ContinuousBatchEngine,
        sl: *ActiveRequest,
        cur_m: usize,
        vis_positions: *std.ArrayList(u32),
        vis_e_vas: *[abi.HIX2_TP_MAX_WORLD]u64,
        vis_p_vas: *[abi.HIX2_TP_MAX_WORLD]u64,
    ) !u32 {
        if (!sl.has_vision or sl.vis_pool_slot == null or self.vm == null) return 0;
        const vp_idx = sl.vis_pool_slot.?;
        const out_dim: usize = @intCast(self.vm.?.cfg.out_dim);
        for (sl.prompt_tokens[sl.prefill_cursor..][0..cur_m], 0..) |tid, local_i| {
            if (tid == cfg.image_token_id) {
                try vis_positions.append(self.allocator, @intCast(local_i));
            }
        }
        if (vis_positions.items.len == 0) return 0;
        if (sl.vis_cursor + vis_positions.items.len > sl.vis_total) {
            vis_positions.clearRetainingCapacity();
            return 0;
        }
        const v_cnt: u32 = @intCast(vis_positions.items.len);
        const slot_slice = self.vis_out_slots[vp_idx];
        const cell_byte_off = @as(usize, sl.vis_cursor) * out_dim * @sizeOf(u16);
        sl.vis_cursor += v_cnt;

        if (self.tp) |*tp| {
            const w: usize = @intCast(tp.world);
            const vis_bytes = @as(usize, v_cnt) * out_dim * @sizeOf(u16);
            const vis_host = try self.allocator.alloc(u8, vis_bytes);
            defer self.allocator.free(vis_host);
            try self.device.copyD2H(vis_host, self.vis_pool_arena.?.buf, slot_slice.offset + cell_byte_off);
            for (0..w) |r| {
                const ws_r = if (r == 0) &self.p_ws else &tp.workspaces[r];
                try ws_r.arena.copyIn(self.device, .{ .va = ws_r.hq_s.va, .offset = ws_r.hq_s.offset, .size = vis_bytes }, vis_host);
                try ws_r.arena.copyIn(self.device, .{ .va = ws_r.vis_pos_s.va, .offset = ws_r.vis_pos_s.offset, .size = vis_positions.items.len * @sizeOf(u32) }, std.mem.sliceAsBytes(vis_positions.items));
                vis_e_vas[r] = ws_r.hq_s.va;
                vis_p_vas[r] = ws_r.vis_pos_s.va;
            }
        } else {
            try self.p_ws.arena.copyIn(self.device, .{ .va = self.p_ws.vis_pos_s.va, .offset = self.p_ws.vis_pos_s.offset, .size = vis_positions.items.len * @sizeOf(u32) }, std.mem.sliceAsBytes(vis_positions.items));
            vis_e_vas[0] = slot_slice.va + cell_byte_off;
            vis_p_vas[0] = self.p_ws.vis_pos_s.va;
        }
        return v_cnt;
    }

    fn runDsparkForSlot(self: *ContinuousBatchEngine, h: *ExecHandles, si: usize, k_r_in: u32) !void {
        const H = cfg.hidden_size;
        const sl = &self.slots[si];
        var dm = &(self.dm.?);
        const dk = self.dk.?;
        const rem_new: u32 = @intCast(sl.max_new_tokens - sl.generated.items.len);
        const k_r: u32 = @min(k_r_in, @min(rem_new - 1, 6));
        const pos_before: usize = sl.seq_pos;
        const use_hot = (dm.hot_vocab_len > 0);
        const is_stoch = (sl.sampling.temperature > 0.0);

        try self.saveSpecSnaps(si);

        var draft_toks: [6]u32 = undefined;
        const d_vocab: usize = if (use_hot) dm.hot_vocab_len else dm.cfg_m.vocab_rows;
        const draft_logits_f16 = if (is_stoch) try self.allocator.alloc(u16, @as(usize, k_r) * d_vocab) else null;
        defer if (draft_logits_f16) |dl| self.allocator.free(dl);

        if (is_stoch) {
            try dm.runDraftStepForReqSampled(
                self.q,
                &self.sig,
                dk,
                si,
                sl.last_tok,
                sl.seq_pos,
                sl.last_taps_bf16,
                k_r,
                use_hot,
                .{
                    .temperature = sl.sampling.temperature,
                    .top_k = sl.sampling.top_k,
                    .top_p = sl.sampling.top_p,
                    .seed = sl.sampling.seed,
                },
                &self.prng_state,
                draft_toks[0..k_r],
                draft_logits_f16.?,
            );
        } else {
            try dm.runDraftStepForReq(
                self.q,
                &self.sig,
                dk,
                si,
                sl.last_tok,
                sl.seq_pos,
                sl.last_taps_bf16,
                0,
                k_r,
                use_hot,
                draft_toks[0..k_r],
                null,
                null,
                null,
                null,
            );
        }

        var ver_in: [7]u32 = undefined;
        ver_in[0] = sl.last_tok;
        for (0..k_r) |i| ver_in[1 + i] = draft_toks[i];
        const ver_n: usize = @as(usize, k_r) + 1;
        var ver_out: [7]u32 = undefined;
        const ver_taps = try self.allocator.alloc(u16, ver_n * decode.NUM_TAPS * H);
        defer self.allocator.free(ver_taps);

        var accepted: usize = 0;
        if (is_stoch) {
            const ver_logits = try self.allocator.alloc(f32, ver_n * @as(usize, self.m.vocab_size));
            defer self.allocator.free(ver_logits);
            if (self.tp) |*tp| {
                try prefill.runVerifySeqRange48VisitTpLogits(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    ver_logits,
                    ver_taps,
                );
                try self.commitExecSignals(h);
            } else {
                try prefill.runVerifySeqRange48VisitLogits(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    ver_logits,
                    ver_taps,
                );
            }
            const vres = try dspark.verifyStochasticFiltered(
                self.allocator,
                draft_toks[0..k_r],
                draft_logits_f16.?,
                dm.hot_ids_host,
                ver_logits,
                self.m.vocab_size,
                decode.SOFTCAP,
                sl.sampling.temperature,
                sl.sampling.top_k,
                sl.sampling.top_p,
                &self.prng_state,
            );
            accepted = vres.n_accepted;
            for (0..accepted) |ai| ver_out[ai] = draft_toks[ai];
            ver_out[accepted] = vres.bonus_or_fix_tok;
        } else {
            if (self.tp) |*tp| {
                try prefill.runVerifySeqRange48VisitTp(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    ver_out[0..ver_n],
                    ver_taps,
                );
                try self.commitExecSignals(h);
            } else {
                try prefill.runVerifySeqRange48Visit(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..ver_n],
                    .{},
                    ver_out[0..ver_n],
                    ver_taps,
                );
            }
            while (accepted < k_r) : (accepted += 1) {
                if (ver_out[accepted] != draft_toks[accepted]) break;
            }
        }

        var commit_n: usize = 0;
        var finished_in_spec = false;
        for (0..(accepted + 1)) |ci| {
            const ctok = ver_out[ci];
            commit_n += 1;
            const hit_eos = if (sl.eos_token_id) |eid| ctok == eid else false;
            const hit_len = (sl.generated.items.len + commit_n >= sl.max_new_tokens);
            if (hit_eos or hit_len) {
                finished_in_spec = true;
                break;
            }
        }

        self.total_spec_steps += 1;
        self.total_spec_proposed += k_r;
        self.total_spec_accepted += accepted;
        self.dspark_sched.observe(@intCast(accepted), k_r);
        const k1 = self.dspark_sched.selectK(1);
        self.spec_k_r = @max(@as(u32, 1), @min(@as(u32, 6), if (k1 > 0) k1 else 1));

        if (!finished_in_spec and commit_n < ver_n) {
            try self.restoreSpecSnapsAndTruncate(si, pos_before);
            if (self.tp) |*tp| {
                try prefill.runPrefillSeqRange48VisitTpEx(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..commit_n],
                    false,
                    null,
                    null,
                    0,
                    null,
                    null,
                );
                try self.commitExecSignals(h);
            } else {
                try prefill.runPrefillSeqRange48Visit(
                    &self.m,
                    &self.p_ws,
                    self.q,
                    &self.sig,
                    self.p3_k,
                    self.kv_mode,
                    si,
                    pos_before,
                    ver_in[0..commit_n],
                    false,
                    null,
                    null,
                );
            }
        }

        if (!finished_in_spec and commit_n > 0) {
            var ctx_pos: [7]u32 = undefined;
            for (0..commit_n) |ci| ctx_pos[ci] = @intCast(pos_before + ci);
            const tap_elems = commit_n * decode.NUM_TAPS * H;
            try dm.precomputeContextKv(self.q, &self.sig, dk, ver_taps[0..tap_elems], ctx_pos[0..commit_n], si);
            @memcpy(sl.last_taps_bf16, ver_taps[(commit_n - 1) * decode.NUM_TAPS * H ..][0 .. decode.NUM_TAPS * H]);
        }

        const next_pos: u32 = @intCast(pos_before + commit_n);
        const last_committed = ver_out[commit_n - 1];
        for (0..commit_n) |ci| {
            if (sl.in_use) {
                sl.seq_pos = next_pos;
                sl.last_tok = last_committed;
                try self.recordCompletedRequest(si, ver_out[ci]);
            }
        }
        self.total_decode_steps += commit_n;
    }

    fn collectDecodingBatch(
        self: *ContinuousBatchEngine,
        dec_slots: *[MAX_ACTIVE_SEQS_LIMIT]usize,
        dec_tokens: *[MAX_ACTIVE_SEQS_LIMIT]u32,
        dec_pos: *[MAX_ACTIVE_SEQS_LIMIT]u32,
        dec_seq_ids: *[MAX_ACTIVE_SEQS_LIMIT]u32,
        need_logits: *bool,
        min_shared: *u32,
    ) usize {
        var n_dec: usize = 0;
        need_logits.* = false;
        min_shared.* = std.math.maxInt(u32);
        for (self.slots, 0..) |sl, si| {
            if (sl.in_use and sl.phase == .decoding) {
                dec_slots[n_dec] = si;
                dec_tokens[n_dec] = sl.last_tok;
                dec_pos[n_dec] = sl.seq_pos;
                dec_seq_ids[n_dec] = @intCast(si);
                if (sl.sampling.temperature > 0.0) need_logits.* = true;
                min_shared.* = @min(min_shared.*, @as(u32, @intCast(sl.shared_prefix_len)));
                n_dec += 1;
            }
        }
        return n_dec;
    }

    fn firstPrefillSlot(self: *const ContinuousBatchEngine) ?usize {
        for (self.slots, 0..) |sl, si| {
            if (sl.in_use and sl.phase == .needs_prefill) return si;
        }
        return null;
    }

    /// Executes one decode-first continuous-batching step:
    ///   1. Admits waiting requests (RadixTree prefix lookup + partial/multi-turn snapshots + batched Queue-1 ViT).
    ///   2. Pre-ensures KV headroom (evicting Radix LRU or preempting/requeueing victims on OOM).
    ///   3. Fuses active decoding slots + next prefill chunk via `runRaggedStep48VisitTp` when both exist;
    ///      otherwise runs adaptive DSpark (`n_dec=1..3`), persistent megakernel (`n_dec=1`), or single-pass
    ///      wide batched decode (`n_dec=1..max_active_seqs`), followed by standalone prefill if needed.
    pub fn step(self: *ContinuousBatchEngine) !bool {
        try self.admitWaiting();
        if (!self.hasActiveWork()) return false;

        // Pre-ensure +2 KV blocks for each currently decoding slot (preemption-safe before building batch lists).
        for (0..self.slots.len) |si| {
            const sl = &self.slots[si];
            if (sl.in_use and sl.phase == .decoding) {
                try self.ensureSeqRangeAllRanks(si, sl.seq_pos, 2);
            }
        }

        var dec_slots: [MAX_ACTIVE_SEQS_LIMIT]usize = undefined;
        var dec_tokens: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_pos: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_seq_ids: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var dec_out: [MAX_ACTIVE_SEQS_LIMIT]u32 = undefined;
        var need_logits = false;
        var min_shared: u32 = std.math.maxInt(u32);
        var n_dec = self.collectDecodingBatch(&dec_slots, &dec_tokens, &dec_pos, &dec_seq_ids, &need_logits, &min_shared);
        const pref_si_opt = self.firstPrefillSlot();

        // Ragged prefill + decode fusion when both active decode slots and a waiting prefill chunk coexist.
        const can_ragged = (n_dec > 0) and (pref_si_opt != null) and
            (self.p_ws.max_chunk > n_dec) and (n_dec <= self.b_ws.max_batch) and
            (self.bk.sconv_res_f32 != null) and
            (self.p3_k.moe_weighted_sum_f32 != null) and
            (self.p3_k.sconv_residual_f32 != null) and
            (self.p3_k.sconv_state_commit_f32 != null);
        if (can_ragged) {
            const pref_si = pref_si_opt.?;
            const psl = &self.slots[pref_si];
            var target_end: usize = psl.prompt_tokens.len;
            if (psl.next_snap_checkpoint > psl.prefill_cursor and psl.next_snap_checkpoint < target_end) {
                target_end = psl.next_snap_checkpoint;
            }
            const max_p = self.p_ws.max_chunk - n_dec;
            const cur_m = @min(max_p, target_end - psl.prefill_cursor);
            if (cur_m > 0) {
                const prem_before = self.total_preemptions;
                try self.ensureSeqRangeAllRanks(pref_si, psl.prefill_cursor, cur_m + 2);
                if (self.total_preemptions != prem_before) {
                    n_dec = self.collectDecodingBatch(&dec_slots, &dec_tokens, &dec_pos, &dec_seq_ids, &need_logits, &min_shared);
                }
                if (n_dec > 0 and psl.in_use and psl.phase == .needs_prefill) {
                    self.stopAllPersistentWorkers();
                    var h = try self.gatherExecHandles(true);
                    const is_prompt_end = (psl.prefill_cursor + cur_m == psl.prompt_tokens.len);
                    const want_taps = is_prompt_end and self.dm != null and (pref_si < self.dm.?.cfg_m.max_reqs);
                    if (want_taps and psl.last_taps_bf16.len == 0) {
                        psl.last_taps_bf16 = try self.allocator.alloc(u16, decode.NUM_TAPS * cfg.hidden_size);
                    }

                    var vis_positions = std.ArrayList(u32).empty;
                    defer vis_positions.deinit(self.allocator);
                    var vis_e_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vis_p_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    const v_cnt = try self.preparePrefillVisChunk(psl, cur_m, &vis_positions, &vis_e_vas, &vis_p_vas);

                    var dec_samp: [MAX_ACTIVE_SEQS_LIMIT]api.SamplingParams = undefined;
                    var any_stoch_rag = (is_prompt_end and psl.sampling.temperature > 0.0);
                    for (0..n_dec) |di| {
                        const sp = self.slots[dec_slots[di]].sampling;
                        if (sp.temperature > 0.0) any_stoch_rag = true;
                        dec_samp[di] = sp;
                    }
                    const pref_samp = psl.sampling;
                    const lm_m: usize = n_dec + @as(usize, if (is_prompt_end) 1 else 0);
                    const need_host_logits = any_stoch_rag and (h.w > 1 or self.p3_k.sample_logits == null);
                    const lm_lg_buf = if (need_host_logits) try self.allocator.alloc(f32, lm_m * @as(usize, self.m.vocab_size)) else null;
                    defer if (lm_lg_buf) |lb| self.allocator.free(lb);

                    var first_tok: u32 = 0;
                    const tp_grp: ?*p2p_tp.TpGroup = if (self.tp) |*tp| &tp.group else null;
                    _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, (n_dec + cur_m) * cfg.hidden_size * 4);
                    try prefill.runRaggedStep48VisitTp(
                        h.m_ptrs[0..h.w],
                        h.p_ws_ptrs[0..h.w],
                        h.r_scratches[0..h.w],
                        h.queues[0..h.w],
                        h.sigs[0..h.w],
                        h.kernels[0..h.w],
                        h.r_kernels[0..h.w],
                        tp_grp,
                        self.kv_mode,
                        dec_tokens[0..n_dec],
                        dec_pos[0..n_dec],
                        dec_seq_ids[0..n_dec],
                        dec_samp[0..n_dec],
                        pref_si,
                        psl.prefill_cursor,
                        psl.prompt_tokens[psl.prefill_cursor..][0..cur_m],
                        is_prompt_end,
                        if (v_cnt > 0) vis_e_vas[0..h.w] else null,
                        if (v_cnt > 0) vis_p_vas[0..h.w] else null,
                        v_cnt,
                        pref_samp,
                        dec_out[0..n_dec],
                        if (is_prompt_end) &first_tok else null,
                        if (want_taps) psl.last_taps_bf16 else null,
                        lm_lg_buf,
                    );
                    self.hazards.flushBarrier();
                    try self.commitExecSignals(&h);

                    self.total_ragged_steps += 1;
                    self.total_decode_steps += 1;
                    self.total_prefill_tokens_computed += cur_m;

                    const V: usize = self.m.vocab_size;
                    for (0..n_dec) |di| {
                        const si = dec_slots[di];
                        var d_tok = dec_out[di];
                        if (lm_lg_buf) |lb| {
                            if (self.slots[si].sampling.temperature > 0.0) {
                                d_tok = self.sampleFromLogits(lb[di * V ..][0..V], self.slots[si].sampling, false);
                            }
                        }
                        if (self.slots[si].in_use) {
                            self.slots[si].seq_pos += 1;
                            self.slots[si].last_tok = d_tok;
                            try self.recordCompletedRequest(si, d_tok);
                        }
                    }

                    if (is_prompt_end and lm_lg_buf != null and psl.sampling.temperature > 0.0) {
                        first_tok = self.sampleFromLogits(lm_lg_buf.?[n_dec * V ..][0..V], psl.sampling, false);
                    }
                    psl.prefill_cursor += cur_m;
                    psl.seq_pos = @intCast(psl.prefill_cursor);
                    try self.savePrefillCheckpointIfReached(pref_si);
                    if (is_prompt_end) {
                        try self.finishPrefillSlot(pref_si, first_tok, want_taps);
                    }
                    return true;
                }
            }
        }

        if (n_dec > 0) {
            const H = cfg.hidden_size;
            try self.syncAllPagerTables();
            var h = try self.gatherExecHandles(false);

            const k_spec_cfg = self.dspark_sched.selectK(@intCast(n_dec));
            var all_can_spec = self.enable_dspark and (k_spec_cfg > 0) and
                (n_dec <= 3) and (self.dm != null) and (self.dk != null) and
                (self.p3_k.copy_bytes_u32 != null);
            if (all_can_spec) {
                for (0..n_dec) |di| {
                    const si = dec_slots[di];
                    const sl = &self.slots[si];
                    const ok_slot = (si < self.dm.?.cfg_m.max_reqs) and
                        (sl.last_taps_bf16.len == decode.NUM_TAPS * H) and
                        (sl.generated.items.len + 1 < sl.max_new_tokens) and
                        (@as(usize, sl.seq_pos) + k_spec_cfg + 2 < self.m.pager.max_seq_len);
                    if (!ok_slot) {
                        all_can_spec = false;
                        break;
                    }
                }
                if (all_can_spec) {
                    const prem_before = self.total_preemptions;
                    for (0..n_dec) |di| {
                        const si = dec_slots[di];
                        self.ensureSeqRangeAllRanks(si, self.slots[si].seq_pos, k_spec_cfg + 2) catch |err| {
                            if (err == error.OutOfMemory) {
                                all_can_spec = false;
                                break;
                            }
                            return err;
                        };
                    }
                    if (self.total_preemptions != prem_before) {
                        n_dec = self.collectDecodingBatch(&dec_slots, &dec_tokens, &dec_pos, &dec_seq_ids, &need_logits, &min_shared);
                        all_can_spec = false;
                    } else if (all_can_spec) {
                        try self.syncAllPagerTables();
                    }
                }
            }

            if (all_can_spec and n_dec > 0) {
                self.stopAllPersistentWorkers();
                for (0..n_dec) |di| {
                    try self.runDsparkForSlot(&h, dec_slots[di], k_spec_cfg);
                }
            } else if (self.tp != null and n_dec == 1 and self.enable_megakernel and (self.m.is_real_weights or !need_logits or self.slots[dec_slots[0]].sampling.temperature > 0.0)) {
                const tp = &(self.tp.?);
                const solo_si = dec_slots[0];
                const solo_sl = &self.slots[solo_si];
                for (0..h.w) |r| {
                    try h.m_ptrs[r].bindPersistentSeq(solo_si);
                    try h.m_ptrs[r].startPersistentWorker(h.queues[r], &h.sigs[r], h.kernels[r].decode_megakernel);
                }
                const need_w_logits = (solo_sl.sampling.temperature > 0.0);
                var doorbells: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..h.w) |r| {
                    doorbells[r] = try h.m_ptrs[r].submitRingDecodeStepOpt(solo_si, solo_sl.seq_pos, solo_sl.last_tok, self.kv_mode, self.dense_mode, false, decode.SOFTCAP, need_w_logits);
                }
                var tok0: u32 = 0;
                for (0..h.w) |r| {
                    const dec = try h.m_ptrs[r].waitRingDecodeStep(doorbells[r]);
                    if (r == 0) tok0 = dec.token_id else if (dec.token_id != tok0) return error.VerificationFailed;
                }
                try tp.group.checkAbort();

                var final_tok = tok0;
                if (solo_sl.sampling.temperature > 0.0) {
                    const full_lg = try self.allocator.alloc(f32, self.m.vocab_size);
                    defer self.allocator.free(full_lg);
                    for (0..h.w) |r| {
                        const mr = h.m_ptrs[r];
                        const raw_l = @as([*]const f32, @ptrCast(@alignCast(mr.out_logits_host_buf.host_ptr.?)))[0..mr.vocab_local];
                        @memcpy(full_lg[mr.vocab_start .. mr.vocab_start + mr.vocab_local], raw_l);
                    }
                    final_tok = self.sampleFromLogits(full_lg, solo_sl.sampling, true);
                }
                self.total_megakernel_steps += 1;
                self.total_decode_steps += 1;
                if (solo_sl.in_use) {
                    solo_sl.seq_pos += 1;
                    solo_sl.last_tok = final_tok;
                    try self.recordCompletedRequest(solo_si, final_tok);
                }
            } else if (self.tp == null and n_dec == 1 and self.enable_megakernel and (self.slots[dec_slots[0]].sampling.temperature == 0.0) and (self.m.is_real_weights or !need_logits)) {
                const solo_si = dec_slots[0];
                const solo_sl = &self.slots[solo_si];
                try self.m.bindPersistentSeq(solo_si);
                try self.m.startPersistentWorker(self.q, &self.sig, self.bk.decode_megakernel);
                const m_db = try self.m.submitRingDecodeStepOpt(solo_si, solo_sl.seq_pos, solo_sl.last_tok, self.kv_mode, self.dense_mode, false, decode.SOFTCAP, false);
                const m_out = try self.m.waitRingDecodeStep(m_db);
                self.total_megakernel_steps += 1;
                self.total_decode_steps += 1;
                if (solo_sl.in_use) {
                    solo_sl.seq_pos += 1;
                    solo_sl.last_tok = m_out.token_id;
                    try self.recordCompletedRequest(solo_si, m_out.token_id);
                }
            } else if (n_dec > 0) {
                self.stopAllPersistentWorkers();
                var samp_arr: [MAX_ACTIVE_SEQS_LIMIT]api.SamplingParams = undefined;
                if (need_logits) {
                    for (0..n_dec) |di| {
                        samp_arr[di] = self.slots[dec_slots[di]].sampling;
                    }
                }
                const l3_prefix: u32 = if (n_dec >= 4 and min_shared >= 256 and min_shared != std.math.maxInt(u32)) min_shared else 0;
                if (self.tp) |*tp| {
                    _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(n_dec * @as(usize, self.m.vocab_local) * 4));
                    try batched_decode.runBatchedDecodeStepTp(
                        h.m_ptrs[0..h.w],
                        h.b_ws_ptrs[0..h.w],
                        h.queues[0..h.w],
                        h.sigs[0..h.w],
                        h.b_kernels[0..h.w],
                        &tp.group,
                        self.kv_mode,
                        self.dense_mode,
                        dec_tokens[0..n_dec],
                        dec_pos[0..n_dec],
                        dec_seq_ids[0..n_dec],
                        l3_prefix,
                        if (need_logits) samp_arr[0..n_dec] else null,
                        dec_out[0..n_dec],
                        null,
                    );
                    self.hazards.flushBarrier();
                    try self.commitExecSignals(&h);
                    for (0..n_dec) |di| {
                        const si = dec_slots[di];
                        if (self.slots[si].in_use) {
                            self.slots[si].seq_pos += 1;
                            self.slots[si].last_tok = dec_out[di];
                            try self.recordCompletedRequest(si, dec_out[di]);
                        }
                    }
                } else {
                    const use_gpu_sampling = need_logits and self.bk.sample_logits != null;
                    const logits_buf = if (need_logits and !use_gpu_sampling) try self.allocator.alloc(f32, n_dec * @as(usize, self.m.vocab_size)) else null;
                    defer if (logits_buf) |lb| self.allocator.free(lb);

                    _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(n_dec * @as(usize, self.m.vocab_size) * 4));
                    try batched_decode.runBatchedDecodeStepWithSampling(
                        &self.m,
                        &self.b_ws,
                        self.q,
                        &self.sig,
                        self.bk,
                        self.kv_mode,
                        self.dense_mode,
                        dec_tokens[0..n_dec],
                        dec_pos[0..n_dec],
                        dec_seq_ids[0..n_dec],
                        l3_prefix,
                        if (use_gpu_sampling) samp_arr[0..n_dec] else null,
                        dec_out[0..n_dec],
                        logits_buf,
                    );
                    self.hazards.flushBarrier();

                    for (0..n_dec) |di| {
                        const si = dec_slots[di];
                        const tok = if (logits_buf) |lb|
                            self.sampleFromLogits(lb[di * @as(usize, self.m.vocab_size) ..][0..self.m.vocab_size], self.slots[si].sampling, false)
                        else
                            dec_out[di];
                        if (self.slots[si].in_use) {
                            self.slots[si].seq_pos += 1;
                            self.slots[si].last_tok = tok;
                            try self.recordCompletedRequest(si, tok);
                        }
                    }
                }
                self.total_decode_steps += 1;
            }
        }

        // 3. Standalone chunked prefill for the first `.needs_prefill` request
        if (self.firstPrefillSlot()) |si| {
            const sl = &self.slots[si];
            self.stopAllPersistentWorkers();
            var target_end: usize = sl.prompt_tokens.len;
            if (sl.next_snap_checkpoint > sl.prefill_cursor and sl.next_snap_checkpoint < target_end) {
                target_end = sl.next_snap_checkpoint;
            }
            const rem = target_end - sl.prefill_cursor;
            const cur_m = @min(self.prefill_chunk, rem);
            const is_prompt_end = (sl.prefill_cursor + cur_m == sl.prompt_tokens.len);

            try self.ensureSeqRangeAllRanks(si, sl.prefill_cursor, cur_m + 2);

            var vis_positions = std.ArrayList(u32).empty;
            defer vis_positions.deinit(self.allocator);
            var vis_e_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var vis_p_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            const v_cnt = try self.preparePrefillVisChunk(sl, cur_m, &vis_positions, &vis_e_vas, &vis_p_vas);

            const want_taps = is_prompt_end and self.dm != null and (si < self.dm.?.cfg_m.max_reqs);
            if (want_taps and sl.last_taps_bf16.len == 0) {
                sl.last_taps_bf16 = try self.allocator.alloc(u16, decode.NUM_TAPS * cfg.hidden_size);
            }

            var first_tok: u32 = 0;
            if (self.tp) |*tp| {
                var h = try self.gatherExecHandles(false);
                _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, cur_m * cfg.hidden_size * 4);
                try prefill.runPrefillSeqRange48VisitTpEx(
                    h.m_ptrs[0..h.w],
                    h.p_ws_ptrs[0..h.w],
                    h.queues[0..h.w],
                    h.sigs[0..h.w],
                    h.kernels[0..h.w],
                    &tp.group,
                    self.kv_mode,
                    si,
                    sl.prefill_cursor,
                    sl.prompt_tokens[sl.prefill_cursor..][0..cur_m],
                    is_prompt_end,
                    if (v_cnt > 0) vis_e_vas[0..h.w] else null,
                    if (v_cnt > 0) vis_p_vas[0..h.w] else null,
                    v_cnt,
                    if (want_taps) sl.last_taps_bf16 else null,
                    if (is_prompt_end) &first_tok else null,
                );
                self.hazards.flushBarrier();
                try self.commitExecSignals(&h);

                if (is_prompt_end and sl.sampling.temperature > 0.0) {
                    const full_lg = try self.allocator.alloc(f32, self.m.vocab_size);
                    defer self.allocator.free(full_lg);
                    for (0..h.w) |r| {
                        const mr = h.m_ptrs[r];
                        const seg = try self.allocator.alloc(f32, mr.vocab_local);
                        defer self.allocator.free(seg);
                        try mr.arena.copyOut(self.device, std.mem.sliceAsBytes(seg), mr.out_logits_slice);
                        @memcpy(full_lg[mr.vocab_start .. mr.vocab_start + mr.vocab_local], seg);
                    }
                    first_tok = self.sampleFromLogits(full_lg, sl.sampling, true);
                }
            } else {
                const use_gpu_sampling = is_prompt_end and (sl.sampling.temperature > 0.0) and (self.p3_k.sample_logits != null);
                const need_prefill_logits = is_prompt_end and (sl.sampling.temperature > 0.0) and !use_gpu_sampling;
                const lg_buf = if (need_prefill_logits) try self.allocator.alloc(f32, self.m.vocab_size) else null;
                defer if (lg_buf) |lb| self.allocator.free(lb);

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
                    if (v_cnt > 0) vis_e_vas[0] else null,
                    if (v_cnt > 0) vis_positions.items else null,
                    if (use_gpu_sampling) sl.sampling else .{},
                    lg_buf,
                    if (want_taps) sl.last_taps_bf16 else null,
                    if (is_prompt_end) &first_tok else null,
                );
                self.hazards.flushBarrier();
                if (lg_buf) |lb| {
                    first_tok = self.sampleFromLogits(lb, sl.sampling, false);
                }
            }

            self.total_prefill_tokens_computed += cur_m;
            sl.prefill_cursor += cur_m;
            sl.seq_pos = @intCast(sl.prefill_cursor);
            try self.savePrefillCheckpointIfReached(si);
            if (is_prompt_end) {
                try self.finishPrefillSlot(si, first_tok, want_taps);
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
    {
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
    var any_rag_fail = false;
    for (0..4) |bi| {
        if (!std.mem.eql(u32, batch_toks[bi].items, cold_b.items)) {
            any_rag_fail = true;
            try out.print("FAIL sched_radix_parity stream {d}: cold={any} batch={any}\n", .{
                bi, cold_b.items, batch_toks[bi].items,
            });
        }
    }
    if (any_rag_fail) return error.VerificationFailed;

    eng.clearRadixCache();
    const d0_def = eng.m.packed_experts[0].desc_w13;
    if (d0_def.w_i3_i8_va != 0 or d0_def.w_i4_i8_va != 0 or d0_def.w_i2_i8_va != 0 or d0_def.row_scale_i8_va == 0 or eng.m.moe_prefill_fp16) {
        return error.VerificationFailed;
    }
    const free_at_end = eng.m.pager.freeBlocksRemaining(5);
    if (free_at_end != free_at_start) {
        try out.print("FAIL sched KV block leak: start={d} end={d}\n", .{ free_at_start, free_at_end });
        return error.VerificationFailed;
    }

    try out.print(
        "[PASS] continuous_batch_sched (4x concurrent radix-hit P=256->272 gen=6): exact_parity=24/24 radix_hits={d} saved_tok={d} wall={d:.2} ms kv_leaks=0 hazards_avoided={d}\n",
        .{ hits_after - hits_before, eng.total_prefill_tokens_saved, ms, eng.hazards.hazards_avoided },
    );

    // -----------------------------------------------------------------------
    // Gate S1: Ragged Prefill + Decode Fusion Parity (2x decode + P=128 prefill)
    // -----------------------------------------------------------------------
    {
        eng.clearRadixCache();
        var p_rag: [128]u32 = undefined;
        for (0..128) |i| p_rag[i] = @intCast((i * 23 + 311) % (decode.VOCAB_SIZE - 16) + 8);
        var cold_rag = std.ArrayList(u32).empty;
        defer cold_rag.deinit(allocator);
        const cold_rid = try eng.enqueue(&p_rag, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == cold_rid) try cold_rag.append(allocator, d.token_id);
            }
        }
        eng.clearRadixCache();

        var d1_toks: [32]u32 = undefined;
        var d2_toks: [32]u32 = undefined;
        for (0..32) |i| {
            d1_toks[i] = @intCast((i * 11 + 501) % (decode.VOCAB_SIZE - 16) + 8);
            d2_toks[i] = @intCast((i * 13 + 701) % (decode.VOCAB_SIZE - 16) + 8);
        }
        const d1_id = try eng.enqueue(&d1_toks, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);
        const d2_id = try eng.enqueue(&d2_toks, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);
        while (eng.slots[0].phase != .decoding or eng.slots[1].phase != .decoding) {
            if (!try eng.step()) break;
            const ds = try eng.takeDeltas(allocator);
            allocator.free(ds);
        }

        const rag_before = eng.total_ragged_steps;
        const rag_id = try eng.enqueue(&p_rag, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        var got_rag = std.ArrayList(u32).empty;
        defer got_rag.deinit(allocator);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == rag_id) try got_rag.append(allocator, d.token_id);
            }
        }
        _ = d1_id;
        _ = d2_id;

        eng.clearRadixCache();
        if (eng.total_ragged_steps <= rag_before) {
            try out.print("FAIL Gate S1: expected ragged_steps > {d}, got {d}\n", .{ rag_before, eng.total_ragged_steps });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, got_rag.items, cold_rag.items)) {
            try out.print("FAIL Gate S1 ragged_fusion_parity: cold={any} got={any}\n", .{ cold_rag.items, got_rag.items });
            return error.VerificationFailed;
        }
        if (eng.m.pager.freeBlocksRemaining(5) != free_at_start) return error.VerificationFailed;
        try out.print("[PASS] Gate S1 ragged_fusion_parity (D=2+P=128): ragged_steps={d} exact_parity=6/6 kv_leaks=0\n", .{
            eng.total_ragged_steps - rag_before,
        });
    }
    }

    // -----------------------------------------------------------------------
    // Gate S2: Partial-Prefix Resume + Multi-Turn Snapshots + LRU Recycling
    // -----------------------------------------------------------------------
    {
        var eng2 = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .max_active_seqs = 8,
            .max_snapshots = 2,
            .prefill_chunk = 128,
            .blocks_per_visit = 256,
            .max_seq_len = 2048,
        }, p3_k, bk, null);
        defer eng2.deinit();
        const f0 = eng2.m.pager.freeBlocksRemaining(5);

        var p_mt: [224]u32 = undefined;
        for (0..224) |i| p_mt[i] = @intCast((i * 29 + 901) % (decode.VOCAB_SIZE - 16) + 8);
        var cold_mt = std.ArrayList(u32).empty;
        defer cold_mt.deinit(allocator);
        {
            const cid = try eng2.enqueue(&p_mt, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
            while (try eng2.step()) {
                const ds = try eng2.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cid) try cold_mt.append(allocator, d.token_id);
                }
            }
            eng2.clearRadixCache();
        }

        // Fill 2 LRU snapshots then recycle with Turn 1 (p_mt[0..128])
        for (0..3) |ti| {
            var p_tmp: [144]u32 = undefined;
            for (0..144) |i| {
                p_tmp[i] = if (ti == 2 and i < 128) p_mt[i] else @intCast((i * 37 + 1200 + ti * 500) % (decode.VOCAB_SIZE - 16) + 8);
            }
            const rid = try eng2.enqueue(&p_tmp, &.{}, .{ .max_tokens = 2, .temperature = 0.0 }, null);
            _ = rid;
            while (try eng2.step()) {
                const ds = try eng2.takeDeltas(allocator);
                allocator.free(ds);
            }
        }

        // Multi-turn extend to full 224 tokens (should resume from 128-token snapshot checkpoint!)
        const saved_before = eng2.total_prefill_tokens_saved;
        var got_mt = std.ArrayList(u32).empty;
        defer got_mt.deinit(allocator);
        const mt_id = try eng2.enqueue(&p_mt, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng2.step()) {
            const ds = try eng2.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == mt_id) try got_mt.append(allocator, d.token_id);
            }
        }
        eng2.clearRadixCache();
        if (eng2.total_prefill_tokens_saved < saved_before + 128) {
            try out.print("FAIL Gate S2: saved_tok_delta={d} < 128\n", .{eng2.total_prefill_tokens_saved - saved_before});
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, got_mt.items, cold_mt.items)) {
            try out.print("FAIL Gate S2 partial_prefix_parity: cold={any} got={any}\n", .{ cold_mt.items, got_mt.items });
            return error.VerificationFailed;
        }
        if (eng2.m.pager.freeBlocksRemaining(5) != f0) return error.VerificationFailed;
        try out.print("[PASS] Gate S2 partial_prefix_multiturn_lru (max_snaps=2): saved_tok={d} exact_parity=4/4 kv_leaks=0\n", .{
            eng2.total_prefill_tokens_saved - saved_before,
        });
    }

    // -----------------------------------------------------------------------
    // Gate S3: Automatic Radix LRU Eviction + KV OOM Preemption / Requeue
    // -----------------------------------------------------------------------
    {
        var eng3 = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .max_active_seqs = 4,
            .max_snapshots = 2,
            .prefill_chunk = 128,
            .blocks_per_visit = 32,
            .max_seq_len = 1024,
        }, p3_k, bk, null);
        defer eng3.deinit();
        const f0 = eng3.m.pager.freeBlocksRemaining(5);

        var prompts_s3: [4][]u32 = @splat(&.{});
        defer for (prompts_s3) |ps| allocator.free(ps);
        var colds_s3: [4]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty);
        defer for (&colds_s3) |*cs| cs.deinit(allocator);

        const lens_s3 = [_]usize{ 253, 253, 253, 190 };
        for (0..4) |ri| {
            prompts_s3[ri] = try allocator.alloc(u32, lens_s3[ri]);
            for (prompts_s3[ri], 0..) |*dst, ti| {
                dst.* = @intCast((ti * 19 + 2000 + ri * 4099) % (decode.VOCAB_SIZE - 16) + 8);
            }
            const cid = try eng3.enqueue(prompts_s3[ri], &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
            while (try eng3.step()) {
                const ds = try eng3.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cid) try colds_s3[ri].append(allocator, d.token_id);
                }
            }
            eng3.clearRadixCache();
        }

        // Warm a dummy 129-tok prefix -> holds 8 blocks in RadixTree
        var dummy: [129]u32 = undefined;
        for (0..129) |i| dummy[i] = @intCast((i * 41 + 9999) % (decode.VOCAB_SIZE - 16) + 8);
        _ = try eng3.enqueue(&dummy, &.{}, .{ .max_tokens = 1, .temperature = 0.0 }, null);
        while (try eng3.step()) {
            const ds = try eng3.takeDeltas(allocator);
            allocator.free(ds);
        }

        var ids_s3: [4]u64 = undefined;
        var gots_s3: [4]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty);
        defer for (&gots_s3) |*gs| gs.deinit(allocator);
        for (0..4) |ri| {
            ids_s3[ri] = try eng3.enqueue(prompts_s3[ri], &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
        }
        while (try eng3.step()) {
            const ds = try eng3.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                for (0..4) |ri| {
                    if (d.req_id == ids_s3[ri]) try gots_s3[ri].append(allocator, d.token_id);
                }
            }
        }
        eng3.clearRadixCache();

        if (eng3.total_radix_evictions < 2 or eng3.total_preemptions == 0) {
            try out.print("FAIL Gate S3: radix_evictions={d} preemptions={d}\n", .{ eng3.total_radix_evictions, eng3.total_preemptions });
            return error.VerificationFailed;
        }
        for (0..4) |ri| {
            if (gots_s3[ri].items.len != colds_s3[ri].items.len) {
                try out.print("FAIL Gate S3 len req {d}: cold={d} got={d}\n", .{ ri, colds_s3[ri].items.len, gots_s3[ri].items.len });
                return error.VerificationFailed;
            }
            if (!std.mem.eql(u32, gots_s3[ri].items, colds_s3[ri].items)) {
                // Mid-decode preemption moves k generated tokens from decode into requeued prefill;
                // verify pre-preemption tokens match cold[0..k] and post-preemption match a cold requeue oracle bit-for-bit.
                var k: usize = 0;
                while (k < gots_s3[ri].items.len and gots_s3[ri].items[k] == colds_s3[ri].items[k]) : (k += 1) {}
                if (k == 0) {
                    try out.print("FAIL Gate S3 parity req {d}: k=0 cold={any} got={any}\n", .{ ri, colds_s3[ri].items, gots_s3[ri].items });
                    return error.VerificationFailed;
                }
                eng3.clearRadixCache();
                const req_p = try allocator.alloc(u32, prompts_s3[ri].len + k);
                defer allocator.free(req_p);
                @memcpy(req_p[0..prompts_s3[ri].len], prompts_s3[ri]);
                @memcpy(req_p[prompts_s3[ri].len..], gots_s3[ri].items[0..k]);
                var req_oracle = std.ArrayList(u32).empty;
                defer req_oracle.deinit(allocator);
                const oid = try eng3.enqueue(req_p, &.{}, .{ .max_tokens = @intCast(colds_s3[ri].items.len - k), .temperature = 0.0 }, null);
                while (try eng3.step()) {
                    const ds = try eng3.takeDeltas(allocator);
                    defer allocator.free(ds);
                    for (ds) |d| {
                        if (d.req_id == oid) try req_oracle.append(allocator, d.token_id);
                    }
                }
                eng3.clearRadixCache();
                if (!std.mem.eql(u32, gots_s3[ri].items[k..], req_oracle.items)) {
                    try out.print("FAIL Gate S3 requeue parity req {d} (k={d}): oracle={any} got={any}\n", .{ ri, k, req_oracle.items, gots_s3[ri].items[k..] });
                    return error.VerificationFailed;
                }
            }
        }
        if (eng3.m.pager.freeBlocksRemaining(5) != f0) {
            try out.print("FAIL Gate S3 KV leak: start={d} end={d}\n", .{ f0, eng3.m.pager.freeBlocksRemaining(5) });
            return error.VerificationFailed;
        }
        try out.print(
            "[PASS] Gate S3 kv_oom_preemption_requeue (bpv=32 4-req oversub): radix_evicted={d} preemptions={d} exact_parity=32/32 kv_leaks=0\n",
            .{ eng3.total_radix_evictions, eng3.total_preemptions },
        );
    }

    // -----------------------------------------------------------------------
    // Gate S4: FP16 MoE Prefill Activation Mode (`moe_prefill_act = .fp16`)
    //          on Single-Copy HI2 VRAM
    // -----------------------------------------------------------------------
    {
        var eng4 = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .fp16,
            .moe_prefill_act = .fp16,
            .max_active_seqs = 4,
            .max_snapshots = 2,
            .prefill_chunk = 128,
            .blocks_per_visit = 128,
            .max_seq_len = 1024,
        }, p3_k, bk, null);
        defer eng4.deinit();
        if (!eng4.m.moe_prefill_fp16) return error.VerificationFailed;
        const d0 = eng4.m.packed_experts[0].desc_w13;
        if (d0.w_i3_i8_va != 0 or d0.w_i4_i8_va != 0 or d0.w_i2_i8_va != 0 or d0.row_scale_i8_va == 0) {
            return error.VerificationFailed;
        }
        const f0 = eng4.m.pager.freeBlocksRemaining(5);

        var p_s4: [144]u32 = undefined;
        for (0..144) |i| p_s4[i] = @intCast((i * 31 + 1701) % (decode.VOCAB_SIZE - 16) + 8);
        var cold_s4 = std.ArrayList(u32).empty;
        defer cold_s4.deinit(allocator);
        {
            const cid = try eng4.enqueue(&p_s4, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
            while (try eng4.step()) {
                const ds = try eng4.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cid) try cold_s4.append(allocator, d.token_id);
                }
            }
            eng4.clearRadixCache();
        }

        // Verify ragged prefill+decode and batched decode in single-copy mode
        var d_s4: [32]u32 = undefined;
        for (0..32) |i| d_s4[i] = @intCast((i * 13 + 777) % (decode.VOCAB_SIZE - 16) + 8);
        _ = try eng4.enqueue(&d_s4, &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
        while (eng4.slots[0].phase != .decoding) {
            if (!try eng4.step()) break;
            const ds = try eng4.takeDeltas(allocator);
            allocator.free(ds);
        }

        const gid = try eng4.enqueue(&p_s4, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        var got_s4 = std.ArrayList(u32).empty;
        defer got_s4.deinit(allocator);
        while (try eng4.step()) {
            const ds = try eng4.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == gid) try got_s4.append(allocator, d.token_id);
            }
        }
        eng4.clearRadixCache();
        if (!std.mem.eql(u32, got_s4.items, cold_s4.items)) {
            try out.print("FAIL Gate S4 moe_prefill_fp16 parity: cold={any} got={any}\n", .{ cold_s4.items, got_s4.items });
            return error.VerificationFailed;
        }
        if (eng4.m.pager.freeBlocksRemaining(5) != f0) return error.VerificationFailed;
        try out.print(
            "[PASS] Gate S4 moe_prefill_fp16 (single-copy FP16 HI2 prefill+decode+ragged): i8_copy_va=0 exact_parity=4/4 kv_leaks=0\n",
            .{},
        );
    }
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
    try std.testing.expectEqual(@as(usize, 4), VIS_OUT_SLOTS);
    const snap = api.EngineMetricsSnapshot{};
    try std.testing.expectEqual(@as(u64, 0), snap.total_preemptions);
    try std.testing.expectEqual(@as(u64, 0), snap.total_radix_evictions);
    try std.testing.expectEqual(@as(u64, 0), snap.total_ragged_steps);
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

    try std.testing.expectEqual(MoePrefillAct.int8, try parseMoePrefillAct("int8"));
    try std.testing.expectEqual(MoePrefillAct.int8, try parseMoePrefillAct("a8"));
    try std.testing.expectEqual(MoePrefillAct.fp16, try parseMoePrefillAct("FP16"));
    try std.testing.expectEqual(MoePrefillAct.fp16, try parseMoePrefillAct("a16"));
    try std.testing.expectError(error.InvalidArgs, parseMoePrefillAct("int4"));

    const valid = try validateEngineConfig(.{ .max_active_seqs = 16, .max_snapshots = 0, .prefill_chunk = 512, .spec_k_r = 5 });
    try std.testing.expectEqual(@as(usize, 16), valid.max_active_seqs);
    try std.testing.expectEqual(@as(usize, 0), valid.max_snapshots);
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_active_seqs = 0 }));
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_active_seqs = 65 }));
    try std.testing.expectError(error.InvalidArgs, validateEngineConfig(.{ .max_snapshots = 200 }));
}
