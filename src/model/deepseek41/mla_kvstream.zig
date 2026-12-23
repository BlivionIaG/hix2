//! Host-RAM MLA compressed KV mirror + per-owner VRAM CLOCK ring ("mla_kvstream")
//! for DeepSeek-V4.1-Flash (`deepseek41`) on discrete RDNA GPUs.
//!
//! Because `main_kv` stores compressed 512-dim FP16 latent rows (`B=1` row =
//! `1024 B` = exact Wave32 burst: 32 lanes x 2 x `uint4`), streaming individual
//! selected rows suffers zero block amplification while allowing heterogeneous
//! per-owner capacities (e.g., `[cap/2, cap/2, cap/2, cap/1]`) to stay in
//! pinned GPU-cached host RAM (`.host_gpu_cached`) backed by small VRAM rings.
//!
//! Disabled on Metal unified memory (`BackendKind.metal` / `METAL_GFX_TARGET`),
//! where DRAM and GPU share a single physical pool and ring mirroring adds pure
//! copy overhead.

const std = @import("std");
const hal = @import("../../hal/hal.zig");
const sparse_kv_ring = @import("../../mem/sparse_kv_ring.zig");

pub const BLOCK_SIZE: u32 = 1;
pub const DEFAULT_HEAD_DIM: u32 = 512;
pub const DEFAULT_ROW_BYTES: usize = 1024;
pub const CTL_LEN: usize = sparse_kv_ring.CTL_LEN;
pub const MAX_OWNERS: usize = 16;
pub const MAX_COPY_CTAS: u32 = 64;
pub const DEFAULT_MAX_BATCH_SLOTS: usize = 64;
pub const INDEXER_SUB_CHUNK: u32 = 64;
pub const INVALID_ROW: i32 = -1;

pub const Stats = sparse_kv_ring.Stats;
pub const OwnerSpec = sparse_kv_ring.OwnerSpec;
pub const OwnerLayout = sparse_kv_ring.OwnerLayout;
pub const resolveSerialRef = sparse_kv_ring.resolveSerialRef;
pub const readLinuxMemAvailableBytes = sparse_kv_ring.readLinuxMemAvailableBytes;

// ABI mirror structs matching `abi/deepseek41/hix2_dsv41_kvstream_abi.h` bit-for-bit.
// Once `hix2_dsv41_kvstream_abi.h` is included from `abi/hix2_abi.h`, these can
// be switched directly to `abi.Hix2Ds41MlaKv*`.
pub const ResolveItem = extern struct {
    selected_va: u64 = 0,
    row_map_va: u64 = 0,
    pos_ptr_va: u64 = 0,
    pos_start: u32 = 0,
    m_tokens: u32 = 0,
    ratio: u32 = 1,
    selected_k: u32 = 0,
    selected_stride: u32 = 0,
    base_row: u32 = 0,
    use_sparse: u32 = 1,
    pad0: u32 = 0,
};

pub const ResolveArgs = extern struct {
    items_va: u64,
    res_va: u64,
    slot_block_va: u64,
    slot_state_va: u64,
    ctl_va: u64,
    miss_row_va: u64,
    miss_slot_va: u64,
    n_items: u32,
    n_rows: u32,
    n_slots: u32,
    pad0: u32 = 0,
};

pub const CopyMissesArgs = extern struct {
    ctl_va: u64,
    miss_row_va: u64,
    miss_slot_va: u64,
    host_mirror_va: u64,
    vram_ring_va: u64,
    row_bytes: u32,
    n_rows: u32,
    n_slots: u32,
    pad0: u32 = 0,
};

comptime {
    if (@sizeOf(ResolveItem) != 56) @compileError("ResolveItem must match Hix2Ds41MlaKvResolveItem (56 bytes)");
    if (@sizeOf(ResolveArgs) != 72) @compileError("ResolveArgs must match Hix2Ds41MlaKvResolveArgs (72 bytes)");
    if (@sizeOf(CopyMissesArgs) != 56) @compileError("CopyMissesArgs must match Hix2Ds41MlaKvCopyMissesArgs (56 bytes)");
}

pub const Config = struct {
    dev_idx: u32 = 0,
    head_dim: u32 = DEFAULT_HEAD_DIM,
    max_items: usize = DEFAULT_MAX_BATCH_SLOTS,
    vram_kind: hal.MemKind = .device_cached,
    host_headroom_bytes: u64 = 8 * 1024 * 1024 * 1024,
    skip_mem_available_check: bool = false,
};

pub const StreamPlan = struct {
    enabled: bool = false,
    n_owners: usize = 0,
    row_bytes: usize = 0,
    owner_ratios: [MAX_OWNERS]u32 = @splat(1),
    owner_host_rows: [MAX_OWNERS]usize = @splat(0),
    owner_ring_slots: [MAX_OWNERS]usize = @splat(0),
    host_total_bytes: u64 = 0,
    vram_ring_bytes: u64 = 0,
    vram_maps_bytes: u64 = 0,
    vram_total_bytes: u64 = 0,
    full_resident_kv_bytes: u64 = 0,
};

pub inline fn isEnabledForBackend(backend_kind: hal.BackendKind) bool {
    return backend_kind != .metal;
}

pub inline fn isUnifiedMemoryTarget(gfx_target: u32) bool {
    return gfx_target == hal.METAL_GFX_TARGET;
}

pub inline fn rowBytes(head_dim: u32) usize {
    return @as(usize, head_dim) * 2;
}

/// Host row capacity for one owner, matching `runner.KvState.initEx`:
/// `ceil(max_seq_len / ratio) + 8`.
pub fn computeOwnerHostCap(max_seq_len: u32, ratio: u32) usize {
    const r: usize = @max(@as(usize, ratio), 1);
    return (@as(usize, max_seq_len) + r - 1) / r + 8;
}

/// Minimum safe VRAM ring slots per owner for `B=1` compressed MLA rows so a
/// single decode step across `max_active_seqs` cannot overflow the ring.
/// With `B=1`, each active token selects at most `index_topk` distinct rows
/// (zero block amplification); floor to `max(256, index_topk)` for small tests.
pub fn computeMinSafeRingSlots(
    max_active_seqs: usize,
    index_topk: u32,
    n_host_rows: usize,
) usize {
    const eff_seqs: usize = @max(max_active_seqs, 1);
    const want = @max(@as(usize, 256), eff_seqs *| @as(usize, index_topk));
    return @min(n_host_rows, want);
}

pub fn computeEffectiveRingSlots(
    kv_resident_tokens: u32,
    ratio: u32,
    n_host_rows: usize,
    min_safe_slots: usize,
    enforce_min_safe: bool,
) usize {
    const r: usize = @max(@as(usize, ratio), 1);
    const req = if (kv_resident_tokens > 0)
        std.math.divCeil(usize, kv_resident_tokens, r) catch unreachable
    else
        min_safe_slots;
    const floored = if (enforce_min_safe) @max(req, min_safe_slots) else @max(req, @as(usize, 1));
    return @min(n_host_rows, floored);
}

/// Compute heterogeneous per-owner streaming plan from DeepSeek-V4.1 owner ratios
/// (e.g. `&.{ 2, 2, 2, 1 }` -> `[cap/2, cap/2, cap/2, cap/1]`).
/// Returns `enabled = false` with zero streaming footprint on Metal UMA.
pub fn planFromParams(
    head_dim: u32,
    owner_ratios: []const u32,
    max_seq_len: u32,
    kv_resident_tokens: u32,
    max_active_seqs: usize,
    index_topk: u32,
    enforce_min_safe: bool,
    backend_kind: hal.BackendKind,
) !StreamPlan {
    if (owner_ratios.len == 0 or owner_ratios.len > MAX_OWNERS) {
        return error.InvalidMlaKvStreamConfig;
    }
    const rb = rowBytes(head_dim);
    if (rb == 0 or (rb & 15) != 0) {
        return error.InvalidMlaKvStreamConfig;
    }

    var plan = StreamPlan{
        .enabled = false,
        .n_owners = owner_ratios.len,
        .row_bytes = rb,
    };

    var full_kv: u64 = 0;
    var specs: [MAX_OWNERS]OwnerSpec = undefined;
    for (owner_ratios, 0..) |raw_r, oi| {
        const r = @max(raw_r, 1);
        const host_rows = computeOwnerHostCap(max_seq_len, r);
        const min_safe = computeMinSafeRingSlots(max_active_seqs, index_topk, host_rows);
        const ring_slots = computeEffectiveRingSlots(
            kv_resident_tokens,
            r,
            host_rows,
            min_safe,
            enforce_min_safe,
        );
        plan.owner_ratios[oi] = r;
        plan.owner_host_rows[oi] = host_rows;
        plan.owner_ring_slots[oi] = ring_slots;
        full_kv +|= @as(u64, host_rows) * @as(u64, rb);
        specs[oi] = .{
            .n_host_blocks = host_rows,
            .n_ring_slots = ring_slots,
            .block_bytes = rb,
            .ratio = r,
        };
    }
    plan.full_resident_kv_bytes = full_kv;

    if (!isEnabledForBackend(backend_kind)) {
        return plan;
    }

    const sizes = try sparse_kv_ring.computePoolSizes(specs[0..owner_ratios.len]);
    plan.enabled = true;
    plan.host_total_bytes = sizes.host_total_bytes;
    plan.vram_ring_bytes = sizes.vram_ring_bytes;
    plan.vram_maps_bytes = sizes.vram_maps_bytes;
    plan.vram_total_bytes = sizes.vram_total_bytes;
    return plan;
}

pub const MlaKvStream = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    cfg: Config,
    row_bytes: usize,
    resolve_items_bytes: usize,
    ring: sparse_kv_ring.SparseKvRing,
    resolve_items_buf: ?hal.GpuBuf = null,
    host_resolve_items: []ResolveItem,
    last_n_items: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        owners: []const OwnerSpec,
        cfg: Config,
    ) !MlaKvStream {
        const rb = rowBytes(cfg.head_dim);
        if (owners.len == 0 or owners.len > MAX_OWNERS or cfg.max_items == 0 or rb == 0 or (rb & 15) != 0) {
            return error.InvalidMlaKvStreamConfig;
        }
        for (owners) |spec| {
            if (spec.block_bytes != rb) return error.InvalidMlaKvStreamConfig;
        }
        if (device) |dev| {
            if (isUnifiedMemoryTarget(dev.gfxTarget(cfg.dev_idx))) {
                return error.UnsupportedOnUnifiedMemory;
            }
        }

        const resolve_items_bytes = std.mem.alignForward(usize, cfg.max_items * @sizeOf(ResolveItem), 256);
        const host_resolve_items = try allocator.alloc(ResolveItem, cfg.max_items);
        errdefer allocator.free(host_resolve_items);
        @memset(host_resolve_items, .{});

        var ring = try sparse_kv_ring.SparseKvRing.init(allocator, device, owners, .{
            .dev_idx = cfg.dev_idx,
            .vram_kind = cfg.vram_kind,
            .host_headroom_bytes = cfg.host_headroom_bytes,
            .skip_mem_available_check = cfg.skip_mem_available_check,
            .reject_unified_memory = true,
        });
        errdefer ring.deinit();

        var resolve_items_buf: ?hal.GpuBuf = null;
        if (device) |dev| {
            resolve_items_buf = try dev.allocMem(cfg.dev_idx, resolve_items_bytes, .host_pinned);
        }

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .row_bytes = rb,
            .resolve_items_bytes = resolve_items_bytes,
            .ring = ring,
            .resolve_items_buf = resolve_items_buf,
            .host_resolve_items = host_resolve_items,
        };
    }

    pub fn initFromPlan(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        plan: StreamPlan,
        cfg: Config,
    ) !MlaKvStream {
        if (!plan.enabled or plan.n_owners == 0) return error.UnsupportedOnUnifiedMemory;
        if (plan.row_bytes != rowBytes(cfg.head_dim)) return error.InvalidMlaKvStreamConfig;

        var specs: [MAX_OWNERS]OwnerSpec = undefined;
        for (0..plan.n_owners) |oi| {
            specs[oi] = .{
                .n_host_blocks = plan.owner_host_rows[oi],
                .n_ring_slots = plan.owner_ring_slots[oi],
                .block_bytes = plan.row_bytes,
                .ratio = plan.owner_ratios[oi],
            };
        }
        return init(allocator, device, specs[0..plan.n_owners], cfg);
    }

    pub fn deinit(self: *MlaKvStream) void {
        if (self.device) |dev| {
            if (self.resolve_items_buf) |b| dev.freeMem(b);
        }
        self.ring.deinit();
        self.allocator.free(self.host_resolve_items);
    }

    pub inline fn ownerCount(self: *const MlaKvStream) usize {
        return self.ring.ownerCount();
    }

    pub inline fn ownerLayout(self: *const MlaKvStream, owner_idx: usize) OwnerLayout {
        return self.ring.ownerLayout(owner_idx);
    }

    pub fn resetOwner(self: *MlaKvStream, owner_idx: usize) !void {
        try self.ring.resetOwner(owner_idx);
    }

    pub fn resetAll(self: *MlaKvStream) !void {
        try self.ring.resetAll();
    }

    pub fn seedOwnerIdentity(self: *MlaKvStream, owner_idx: usize, prefix_rows: usize) !void {
        try self.ring.seedOwnerIdentity(owner_idx, prefix_rows);
    }

    pub fn writeResolveItems(self: *MlaKvStream, items: []const ResolveItem) !void {
        if (items.len > self.cfg.max_items) return error.TooManyResolveItems;
        if (items.len == 0) {
            self.last_n_items = 0;
            return;
        }
        @memcpy(self.host_resolve_items[0..items.len], items);
        if (self.device) |dev| {
            try dev.copyH2D(
                self.resolve_items_buf.?,
                0,
                std.mem.sliceAsBytes(self.host_resolve_items[0..items.len]),
            );
        }
        self.last_n_items = @intCast(items.len);
    }

    pub fn makeResolveArgs(self: *const MlaKvStream, owner_idx: usize, n_items: u32) ResolveArgs {
        const lo = self.ring.ownerLayout(owner_idx);
        return .{
            .items_va = self.resolveItemsVa(),
            .res_va = self.ring.resVa(owner_idx),
            .slot_block_va = self.ring.slotBlockVa(owner_idx),
            .slot_state_va = self.ring.slotStateVa(owner_idx),
            .ctl_va = self.ring.ctlVa(owner_idx),
            .miss_row_va = self.ring.missBlockVa(owner_idx),
            .miss_slot_va = self.ring.missSlotVa(owner_idx),
            .n_items = n_items,
            .n_rows = @intCast(lo.n_host_blocks),
            .n_slots = @intCast(lo.n_ring_slots),
        };
    }

    pub fn makeCopyMissesArgs(self: *const MlaKvStream, owner_idx: usize) CopyMissesArgs {
        const lo = self.ring.ownerLayout(owner_idx);
        return .{
            .ctl_va = self.ring.ctlVa(owner_idx),
            .miss_row_va = self.ring.missBlockVa(owner_idx),
            .miss_slot_va = self.ring.missSlotVa(owner_idx),
            .host_mirror_va = self.ring.hostOwnerVa(owner_idx),
            .vram_ring_va = self.ring.ringOwnerVa(owner_idx),
            .row_bytes = @intCast(self.row_bytes),
            .n_rows = @intCast(lo.n_host_blocks),
            .n_slots = @intCast(lo.n_ring_slots),
        };
    }

    pub fn resolveGrid() [3]u32 {
        return .{ 1, 1, 1 };
    }

    pub fn resolveBlock() [3]u32 {
        return .{ 1024, 1, 1 };
    }

    pub fn copyMissesGrid(self: *const MlaKvStream, owner_idx: usize) [3]u32 {
        const n_slots: u32 = @intCast(self.ring.ownerLayout(owner_idx).n_ring_slots);
        return .{ @min(@max(n_slots, 1), MAX_COPY_CTAS), 1, 1 };
    }

    pub fn copyMissesBlock() [3]u32 {
        return .{ 256, 1, 1 };
    }

    pub fn snapshotOwnerStats(self: *const MlaKvStream, owner_idx: usize) !Stats {
        return self.ring.snapshotOwnerStats(owner_idx);
    }

    pub fn snapshotStats(self: *const MlaKvStream) !Stats {
        return self.ring.snapshotStats();
    }

    pub fn hostMirrorBytes(self: *const MlaKvStream) u64 {
        return self.ring.hostMirrorBytes();
    }

    pub fn vramTotalBytes(self: *const MlaKvStream) u64 {
        return self.ring.vramTotalBytes();
    }

    pub fn hostOwnerVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.hostOwnerVa(owner_idx);
    }

    pub fn ringOwnerVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.ringOwnerVa(owner_idx);
    }

    pub fn resVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.resVa(owner_idx);
    }

    pub fn slotBlockVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.slotBlockVa(owner_idx);
    }

    pub fn slotStateVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.slotStateVa(owner_idx);
    }

    pub fn ctlVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.ctlVa(owner_idx);
    }

    pub fn missRowVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.missBlockVa(owner_idx);
    }

    pub fn missSlotVa(self: *const MlaKvStream, owner_idx: usize) u64 {
        return self.ring.missSlotVa(owner_idx);
    }

    pub fn resolveItemsVa(self: *const MlaKvStream) u64 {
        return if (self.resolve_items_buf) |b| b.va else @intFromPtr(self.host_resolve_items.ptr);
    }
};

// ===========================================================================
// Unit Tests
// ===========================================================================

test "mla_kvstream B=1 1KiB sizing, [cap/2, cap/2, cap/2, cap/1] plan, and Metal UMA gate" {
    const ratios = [_]u32{ 2, 2, 2, 1 };
    try std.testing.expectEqual(@as(usize, 1024), rowBytes(DEFAULT_HEAD_DIM));
    try std.testing.expectEqual(@as(usize, 131_080), computeOwnerHostCap(262_144, 2));
    try std.testing.expectEqual(@as(usize, 262_152), computeOwnerHostCap(262_144, 1));
    try std.testing.expectEqual(@as(usize, 2048), computeMinSafeRingSlots(1, 2048, 131_080));
    try std.testing.expectEqual(@as(usize, 8192), computeMinSafeRingSlots(4, 2048, 131_080));
    try std.testing.expectEqual(@as(usize, 256), computeMinSafeRingSlots(1, 64, 1024));
    try std.testing.expectEqual(@as(usize, 16), computeEffectiveRingSlots(32, 2, 128, 256, false));
    try std.testing.expectEqual(@as(usize, 128), computeEffectiveRingSlots(32, 2, 128, 256, true));

    // Discrete RDNA2 (`kfd_aql`): enabled, huge VRAM savings vs full 262K KV.
    const plan_rdna = try planFromParams(512, &ratios, 262_144, 16_384, 4, 2048, true, .kfd_aql);
    try std.testing.expect(plan_rdna.enabled);
    try std.testing.expectEqual(@as(usize, 4), plan_rdna.n_owners);
    try std.testing.expectEqual(@as(usize, 1024), plan_rdna.row_bytes);
    try std.testing.expectEqual(@as(usize, 131_080), plan_rdna.owner_host_rows[0]);
    try std.testing.expectEqual(@as(usize, 131_080), plan_rdna.owner_host_rows[1]);
    try std.testing.expectEqual(@as(usize, 131_080), plan_rdna.owner_host_rows[2]);
    try std.testing.expectEqual(@as(usize, 262_152), plan_rdna.owner_host_rows[3]);
    try std.testing.expectEqual(@as(usize, 8192), plan_rdna.owner_ring_slots[0]);
    try std.testing.expectEqual(@as(usize, 16_384), plan_rdna.owner_ring_slots[3]);
    try std.testing.expect(plan_rdna.vram_total_bytes < plan_rdna.full_resident_kv_bytes / 10);

    // Metal unified memory: cleanly gated off with zero streaming footprint.
    const plan_mtl = try planFromParams(512, &ratios, 262_144, 16_384, 4, 2048, true, .metal);
    try std.testing.expect(!plan_mtl.enabled);
    try std.testing.expectEqual(@as(u64, 0), plan_mtl.host_total_bytes);
    try std.testing.expectEqual(@as(u64, 0), plan_mtl.vram_total_bytes);
    try std.testing.expectEqual(plan_rdna.full_resident_kv_bytes, plan_mtl.full_resident_kv_bytes);

    // Invalid configs fail cleanly.
    try std.testing.expectError(
        error.InvalidMlaKvStreamConfig,
        planFromParams(512, &.{}, 4096, 1024, 1, 512, true, .kfd_aql),
    );
    try std.testing.expectError(
        error.InvalidMlaKvStreamConfig,
        planFromParams(515, &ratios, 4096, 1024, 1, 512, true, .kfd_aql),
    );
}

test "mla_kvstream rejects Metal DeviceHAL on init" {
    const MockMetal = struct {
        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(_: *anyopaque, _: u32, _: usize, _: hal.MemKind) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn freeMem(_: *anyopaque, _: hal.GpuBuf) void {}
        fn enablePeer(_: *anyopaque, _: u32, _: u32, b: hal.GpuBuf) hal.Error!u64 {
            return b.va;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {}
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {}
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {}
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {}
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {}
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {}
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {}
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 32;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return hal.METAL_GFX_TARGET;
        }
        fn beginGraph(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {}
        fn endGraph(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {}
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {}

        const vtable = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeer,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraph,
            .endGraphCapture = endGraph,
            .replayGraph = replayGraph,
        };
    };

    var dummy: u8 = 0;
    const dev = hal.DeviceHAL{ .ctx = &dummy, .vtable = &MockMetal.vtable };
    const res = MlaKvStream.init(std.testing.allocator, dev, &.{
        .{ .n_host_blocks = 32, .n_ring_slots = 8, .block_bytes = 1024, .ratio = 2 },
    }, .{ .skip_mem_available_check = true });
    try std.testing.expectError(error.UnsupportedOnUnifiedMemory, res);
}

test "mla_kvstream host-emulated 4-owner [cap/2,cap/2,cap/2,cap/1] CLOCK oracle & 1KiB row copies" {
    const alloc = std.testing.allocator;
    const owners = [_]OwnerSpec{
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 32, .n_ring_slots = 6, .block_bytes = 1024, .ratio = 2 },
        .{ .n_host_blocks = 64, .n_ring_slots = 12, .block_bytes = 1024, .ratio = 1 },
    };

    var stream = try MlaKvStream.init(alloc, null, &owners, .{ .max_items = 64 });
    defer stream.deinit();

    // Launch dimensions match the ABI contract.
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, MlaKvStream.resolveGrid());
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, MlaKvStream.resolveBlock());
    try std.testing.expectEqual([3]u32{ 6, 1, 1 }, stream.copyMissesGrid(0));
    try std.testing.expectEqual([3]u32{ 12, 1, 1 }, stream.copyMissesGrid(3));
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, MlaKvStream.copyMissesBlock());

    // Populate distinct 1 KiB rows in each owner's host mirror and check ABI args.
    for (0..4) |oi| {
        const host = stream.ring.hostOwnerSlice(oi).?;
        const n_rows = stream.ownerLayout(oi).n_host_blocks;
        for (0..n_rows) |r| {
            @memset(host[r * 1024 ..][0..1024], @intCast((oi * 64 + r) & 0xFF));
        }
        const ra = stream.makeResolveArgs(oi, 1);
        const ca = stream.makeCopyMissesArgs(oi);
        try std.testing.expectEqual(@as(u32, @intCast(n_rows)), ra.n_rows);
        try std.testing.expectEqual(@as(u32, 1024), ca.row_bytes);
        try std.testing.expectEqual(ra.ctl_va, ca.ctl_va);
        try std.testing.expectEqual(stream.missRowVa(oi), ca.miss_row_va);
        try std.testing.expectEqual(stream.missSlotVa(oi), ca.miss_slot_va);
    }

    // Write resolve items and verify copy-miss bounds.
    try stream.writeResolveItems(&.{.{
        .pos_start = 64,
        .m_tokens = 1,
        .ratio = 2,
        .selected_k = 4,
        .selected_stride = 4,
        .use_sparse = 1,
    }});
    try std.testing.expectEqual(@as(u32, 1), stream.last_n_items);

    // Helper simulating `hix2_ds41_mla_kv_resolve_meta` + `hix2_ds41_mla_kv_copy_misses`.
    const runStep = struct {
        fn exec(a: std.mem.Allocator, s: *MlaKvStream, oi: usize, sel_rows: []const i32) !void {
            const m = s.ring.emuOwnerMaps(oi).?;
            try resolveSerialRef(a, sel_rows, m.res, m.slot_block, m.slot_state, m.ctl, m.miss_block, m.miss_slot);
            const placed: usize = @intCast(@max(0, m.ctl[2]));
            const host = s.ring.hostOwnerSlice(oi).?;
            const vram = s.ring.emuOwnerRingSlice(oi).?;
            for (0..placed) |k| {
                const src_r: usize = @intCast(m.miss_block[k]);
                const dst_s: usize = @intCast(m.miss_slot[k]);
                @memcpy(vram[dst_s * 1024 ..][0..1024], host[src_r * 1024 ..][0..1024]);
            }
        }
    }.exec;

    // Owner 0 (ratio=2, 6 slots): warm identity, hit dedup, CLOCK eviction, verify 1 KiB payload.
    try runStep(alloc, &stream, 0, &.{ 5, 0, 2, -1, 5 });
    const m0 = stream.ring.emuOwnerMaps(0).?;
    const v0 = stream.ring.emuOwnerRingSlice(0).?;
    const h0 = stream.ring.hostOwnerSlice(0).?;
    try std.testing.expectEqual(@as(i32, 3), m0.ctl[2]);
    try std.testing.expectEqualSlices(u8, h0[5 * 1024 ..][0..1024], v0[@as(usize, @intCast(m0.res[5])) * 1024 ..][0..1024]);

    // Owner 0 Epoch 2: fill ring + keep row 0 hot (heat=2).
    try runStep(alloc, &stream, 0, &.{ 0, 10, 11, 12 });
    try std.testing.expectEqual(@as(i32, 0), m0.ctl[3]);
    try std.testing.expectEqual(@as(i32, 0), m0.res[0]);
    try std.testing.expectEqual(@as(i32, 2), m0.slot_state[0 * 2 + 1]);

    // Owner 0 Epoch 3: evict cold slots while keeping row 0 protected.
    try runStep(alloc, &stream, 0, &.{ 0, 20, 21 });
    try std.testing.expectEqual(@as(i32, 0), m0.res[0]);
    try std.testing.expectEqualSlices(u8, h0[20 * 1024 ..][0..1024], v0[@as(usize, @intCast(m0.res[20])) * 1024 ..][0..1024]);
    try std.testing.expectEqualSlices(u8, h0[21 * 1024 ..][0..1024], v0[@as(usize, @intCast(m0.res[21])) * 1024 ..][0..1024]);

    // Owner 3 (ratio=1, 12 slots): handles 10 distinct misses without overflow.
    try runStep(alloc, &stream, 3, &.{ 40, 41, 42, 43, 44, 45, 46, 47, 48, 49 });
    const m3 = stream.ring.emuOwnerMaps(3).?;
    const v3 = stream.ring.emuOwnerRingSlice(3).?;
    const h3 = stream.ring.hostOwnerSlice(3).?;
    try std.testing.expectEqual(@as(i32, 0), m3.ctl[3]);
    try std.testing.expectEqual(@as(i32, 10), m3.ctl[2]);
    for (40..50) |r| {
        const s: usize = @intCast(m3.res[r]);
        try std.testing.expectEqualSlices(u8, h3[r * 1024 ..][0..1024], v3[s * 1024 ..][0..1024]);
    }

    // Aggregate stats across heterogeneous owners.
    const st = try stream.snapshotStats();
    try std.testing.expectEqual(@as(u64, 2), st.total_hits);
    try std.testing.expectEqual(@as(u64, 18), st.total_misses);
    try std.testing.expectEqual(@as(u64, 18), st.total_placed);
    try std.testing.expect(!st.any_overflow);

    // Owner 1 overflow latch (> 6 distinct misses) does not contaminate owner 0 or 3.
    try runStep(alloc, &stream, 1, &.{ 1, 2, 3, 4, 5, 6, 7 });
    try std.testing.expect((try stream.snapshotOwnerStats(1)).any_overflow);
    try std.testing.expect(!(try stream.snapshotOwnerStats(0)).any_overflow);
    try std.testing.expect(!(try stream.snapshotOwnerStats(3)).any_overflow);
}
