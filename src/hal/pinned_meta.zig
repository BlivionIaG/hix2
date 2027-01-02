//! Reusable coalesced `.host_pinned` metadata upload ring for multi-rank GPU steps.
//!
//! Replaces scattered per-slot / per-rank `device.copyH2D` calls (each of which incurs
//! a `host_write_gen` bump + `sfence` + PCIe BAR volatile read-back on KFD AQL, or a
//! synchronous blit on small-BAR GPUs) with:
//!   - 1 contiguous `.host_pinned` allocation per rank partitioned into `num_slots`
//!     cacheline-aligned slots (e.g. `2` for double-buffered `io_slot 0/1`),
//!   - pure host-RAM `@memcpy` writes for every metadata field (`tok_ids`, `pos`,
//!     `seq_ids`, `resolve_items`, etc.),
//!   - **1 single store release fence** (`sfence` / `dmb ishst`) across all ranks on
//!     `commit()`, with **0 PCIe BAR read-backs** and **0 `copyH2D` calls**,
//!   - graceful fallback to **1 coalesced `copyH2D` per rank** when a backend cannot
//!     provide a host-mapped `.host_pinned` buffer,
//!   - explicit `slot_inflight` ownership guards so double-buffered `io_slot 0/1`
//!     writes can never clobber an active in-flight GPU step.

const std = @import("std");
const builtin = @import("builtin");
const hal = @import("hal.zig");

pub const PinnedMetaError = error{
    InvalidConfig,
    InvalidRank,
    InvalidSlot,
    SlotInFlight,
    OutOfBounds,
    OutOfMemory,
};

/// Orders prior host writes to `.host_pinned` coherent memory before GPU doorbell
/// submission without performing any PCIe BAR read-back.
pub inline fn releaseHostStoreFence() void {
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb ishst" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

/// Orders host reads from `.host_pinned` coherent memory after GPU signal completion
/// without issuing a `copyD2H` blit transfer.
pub inline fn acquireHostLoadFence() void {
    if (comptime builtin.cpu.arch == .x86_64) {
        asm volatile ("lfence" ::: .{ .memory = true });
    } else if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb ishld" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

pub const FieldSpec = struct {
    offset: usize,
    size: usize,
    alignment: usize,
};

pub const SlotLayout = struct {
    used_bytes: usize,
    slot_stride: usize,
    slot_alignment: usize,
};

/// Builds a compact, aligned byte layout for a single metadata slot.
pub const LayoutBuilder = struct {
    cursor: usize = 0,

    pub fn addBytes(self: *LayoutBuilder, size: usize, alignment: usize) PinnedMetaError!FieldSpec {
        const eff_align = @max(@as(usize, 1), alignment);
        if (!std.math.isPowerOfTwo(eff_align)) return error.InvalidConfig;
        const off = std.mem.alignForward(usize, self.cursor, eff_align);
        const end = std.math.add(usize, off, size) catch return error.OutOfBounds;
        self.cursor = end;
        return .{
            .offset = off,
            .size = size,
            .alignment = eff_align,
        };
    }

    pub fn addArray(self: *LayoutBuilder, comptime T: type, count: usize, min_align: usize) PinnedMetaError!FieldSpec {
        const bytes = std.math.mul(usize, count, @sizeOf(T)) catch return error.OutOfBounds;
        return self.addBytes(bytes, @max(@alignOf(T), min_align));
    }

    pub fn addValue(self: *LayoutBuilder, comptime T: type, min_align: usize) PinnedMetaError!FieldSpec {
        return self.addArray(T, 1, min_align);
    }

    pub fn finish(self: *const LayoutBuilder, slot_alignment: usize) PinnedMetaError!SlotLayout {
        const eff_align = @max(@as(usize, 64), slot_alignment);
        if (!std.math.isPowerOfTwo(eff_align)) return error.InvalidConfig;
        const used = @max(@as(usize, 1), self.cursor);
        const stride = std.mem.alignForward(usize, used, eff_align);
        return .{
            .used_bytes = self.cursor,
            .slot_stride = stride,
            .slot_alignment = eff_align,
        };
    }
};

pub const CommitStats = struct {
    pinned_ranks: usize = 0,
    fallback_copy_h2d_calls: usize = 0,
    fences_emitted: usize = 0,
    bytes_written: usize = 0,
};

const RankBuf = struct {
    dev_idx: u32,
    buf: hal.GpuBuf,
    is_pinned: bool,
    /// Single contiguous fallback staging buffer (empty when `is_pinned == true`).
    stage: []u8 = &.{},
    dirty: bool = false,
    dirty_lo: usize = std.math.maxInt(usize),
    dirty_hi: usize = 0,
};

/// Multi-rank, multi-slot coalesced `.host_pinned` metadata staging ring.
/// Supports arbitrary rank count and slot count (zero hardcoded hardware limits).
pub const PinnedMetaRing = struct {
    allocator: std.mem.Allocator,
    layout: SlotLayout,
    num_slots: usize,
    ranks: []RankBuf,
    slot_inflight: []bool,
    total_commits: u64 = 0,
    total_pinned_commits: u64 = 0,
    total_fallback_h2d: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_indices: []const u32,
        layout: SlotLayout,
        num_slots: usize,
    ) (PinnedMetaError || hal.Error)!PinnedMetaRing {
        if (dev_indices.len == 0 or num_slots == 0 or layout.slot_stride == 0) {
            return error.InvalidConfig;
        }
        const total_bytes = std.math.mul(usize, layout.slot_stride, num_slots) catch return error.OutOfBounds;

        const ranks = try allocator.alloc(RankBuf, dev_indices.len);
        errdefer allocator.free(ranks);

        const slot_inflight = try allocator.alloc(bool, num_slots);
        errdefer allocator.free(slot_inflight);
        @memset(slot_inflight, false);

        var inited: usize = 0;
        errdefer {
            for (ranks[0..inited]) |rb| {
                if (rb.stage.len > 0) allocator.free(rb.stage);
                device.freeMem(rb.buf);
            }
        }

        for (dev_indices, 0..) |dev_idx, r| {
            var pinned_ok = false;
            var buf: hal.GpuBuf = undefined;
            if (device.allocMem(dev_idx, total_bytes, .host_pinned)) |b| {
                buf = b;
                pinned_ok = (b.host_ptr != null);
            } else |_| {
                buf = try device.allocMem(dev_idx, total_bytes, .device_cached);
                pinned_ok = false;
            }
            errdefer device.freeMem(buf);

            var stage: []u8 = &.{};
            if (!pinned_ok) {
                stage = try allocator.alloc(u8, layout.slot_stride);
                @memset(stage, 0);
            } else if (buf.host_ptr) |hp| {
                @memset(hp[0..total_bytes], 0);
            }

            ranks[r] = .{
                .dev_idx = dev_idx,
                .buf = buf,
                .is_pinned = pinned_ok,
                .stage = stage,
            };
            inited += 1;
        }

        return .{
            .allocator = allocator,
            .layout = layout,
            .num_slots = num_slots,
            .ranks = ranks,
            .slot_inflight = slot_inflight,
        };
    }

    pub fn deinit(self: *PinnedMetaRing, device: hal.DeviceHAL) void {
        for (self.ranks) |rb| {
            if (rb.stage.len > 0) self.allocator.free(rb.stage);
            device.freeMem(rb.buf);
        }
        self.allocator.free(self.ranks);
        self.allocator.free(self.slot_inflight);
        self.* = undefined;
    }

    pub fn rankCount(self: *const PinnedMetaRing) usize {
        return self.ranks.len;
    }

    pub fn isRankPinned(self: *const PinnedMetaRing, rank: usize) bool {
        if (rank >= self.ranks.len) return false;
        return self.ranks[rank].is_pinned;
    }

    pub fn allRanksPinned(self: *const PinnedMetaRing) bool {
        if (self.ranks.len == 0) return false;
        for (self.ranks) |rb| {
            if (!rb.is_pinned) return false;
        }
        return true;
    }

    pub fn isSlotInflight(self: *const PinnedMetaRing, slot: usize) bool {
        if (slot >= self.num_slots) return false;
        return self.slot_inflight[slot];
    }

    pub fn markSlotInflight(self: *PinnedMetaRing, slot: usize) PinnedMetaError!void {
        if (slot >= self.num_slots) return error.InvalidSlot;
        if (self.slot_inflight[slot]) return error.SlotInFlight;
        self.slot_inflight[slot] = true;
    }

    pub fn markSlotRetired(self: *PinnedMetaRing, slot: usize) PinnedMetaError!void {
        if (slot >= self.num_slots) return error.InvalidSlot;
        self.slot_inflight[slot] = false;
    }

    pub fn slotVa(self: *const PinnedMetaRing, rank: usize, slot: usize) PinnedMetaError!u64 {
        if (rank >= self.ranks.len) return error.InvalidRank;
        if (slot >= self.num_slots) return error.InvalidSlot;
        return self.ranks[rank].buf.va + @as(u64, @intCast(slot * self.layout.slot_stride));
    }

    pub fn fieldVa(self: *const PinnedMetaRing, rank: usize, slot: usize, field: FieldSpec) PinnedMetaError!u64 {
        const base = try self.slotVa(rank, slot);
        if (field.offset + field.size > self.layout.slot_stride) return error.OutOfBounds;
        return base + @as(u64, @intCast(field.offset));
    }

    /// Starts a coalesced write batch targeting `slot`. Rejects overwrites while
    /// `slot` is marked in-flight on the GPU.
    pub fn beginSlot(self: *PinnedMetaRing, slot: usize) PinnedMetaError!SlotBatch {
        if (slot >= self.num_slots) return error.InvalidSlot;
        if (self.slot_inflight[slot]) return error.SlotInFlight;
        for (self.ranks) |*rb| {
            rb.dirty = false;
            rb.dirty_lo = std.math.maxInt(usize);
            rb.dirty_hi = 0;
        }
        return .{
            .ring = self,
            .slot = slot,
            .bytes_written = 0,
        };
    }

    /// Reads GPU-produced bytes from `field` in `slot` for `rank`.
    /// Uses a single load-acquire fence directly from `.host_pinned` RAM (0 `copyD2H` blits),
    /// or falls back to `device.copyD2H` when the rank is not host-mapped.
    pub fn readBytes(
        self: *const PinnedMetaRing,
        device: hal.DeviceHAL,
        rank: usize,
        slot: usize,
        field: FieldSpec,
        dst: []u8,
    ) (PinnedMetaError || hal.Error)!void {
        if (rank >= self.ranks.len) return error.InvalidRank;
        if (slot >= self.num_slots) return error.InvalidSlot;
        if (dst.len > field.size or field.offset + dst.len > self.layout.slot_stride) return error.OutOfBounds;
        if (dst.len == 0) return;

        const rb = self.ranks[rank];
        const byte_off = slot * self.layout.slot_stride + field.offset;
        if (rb.is_pinned) {
            acquireHostLoadFence();
            const hp = rb.buf.host_ptr.?;
            @memcpy(dst, hp[byte_off .. byte_off + dst.len]);
            return;
        }
        try device.copyD2H(dst, rb.buf, byte_off);
    }

    pub fn readSlice(
        self: *const PinnedMetaRing,
        device: hal.DeviceHAL,
        comptime T: type,
        rank: usize,
        slot: usize,
        field: FieldSpec,
        dst: []T,
    ) (PinnedMetaError || hal.Error)!void {
        try self.readBytes(device, rank, slot, field, std.mem.sliceAsBytes(dst));
    }
};

pub const SlotBatch = struct {
    ring: *PinnedMetaRing,
    slot: usize,
    bytes_written: usize = 0,
    committed: bool = false,

    pub fn writeBytes(self: *SlotBatch, rank: usize, field: FieldSpec, src: []const u8) PinnedMetaError!void {
        if (rank >= self.ring.ranks.len) return error.InvalidRank;
        if (src.len > field.size or field.offset + src.len > self.ring.layout.slot_stride) {
            return error.OutOfBounds;
        }
        if (src.len == 0) return;
        const rb = &self.ring.ranks[rank];
        if (rb.is_pinned) {
            const hp = rb.buf.host_ptr.?;
            const off = self.slot * self.ring.layout.slot_stride + field.offset;
            @memcpy(hp[off .. off + src.len], src);
        } else {
            @memcpy(rb.stage[field.offset .. field.offset + src.len], src);
        }
        rb.dirty = true;
        rb.dirty_lo = @min(rb.dirty_lo, field.offset);
        rb.dirty_hi = @max(rb.dirty_hi, field.offset + src.len);
        self.bytes_written += src.len;
    }

    pub fn writeSlice(self: *SlotBatch, comptime T: type, rank: usize, field: FieldSpec, items: []const T) PinnedMetaError!void {
        try self.writeBytes(rank, field, std.mem.sliceAsBytes(items));
    }

    pub fn writeValue(self: *SlotBatch, comptime T: type, rank: usize, field: FieldSpec, val: T) PinnedMetaError!void {
        try self.writeBytes(rank, field, std.mem.asBytes(&val));
    }

    pub fn broadcastBytes(self: *SlotBatch, field: FieldSpec, src: []const u8) PinnedMetaError!void {
        for (0..self.ring.ranks.len) |r| {
            try self.writeBytes(r, field, src);
        }
    }

    pub fn broadcastSlice(self: *SlotBatch, comptime T: type, field: FieldSpec, items: []const T) PinnedMetaError!void {
        try self.broadcastBytes(field, std.mem.sliceAsBytes(items));
    }

    pub fn broadcastValue(self: *SlotBatch, comptime T: type, field: FieldSpec, val: T) PinnedMetaError!void {
        try self.broadcastBytes(field, std.mem.asBytes(&val));
    }

    /// Discards dirty markers if caller aborts before `commit()`.
    pub fn discard(self: *SlotBatch) void {
        if (self.committed) return;
        for (self.ring.ranks) |*rb| {
            rb.dirty = false;
            rb.dirty_lo = std.math.maxInt(usize);
            rb.dirty_hi = 0;
        }
        self.committed = true;
    }

    /// Flushes all staged writes across all dirty ranks:
    /// - Pinned ranks: **1 single store release fence** across all ranks, **0 `copyH2D` calls**,
    ///   **0 PCIe BAR read-backs**.
    /// - Non-pinned fallback ranks: **1 coalesced `copyH2D`** covering `[dirty_lo .. dirty_hi]` per rank.
    pub fn commit(self: *SlotBatch, device: hal.DeviceHAL) (PinnedMetaError || hal.Error)!CommitStats {
        var stats = CommitStats{ .bytes_written = self.bytes_written };
        defer self.discard();

        var any_pinned = false;
        const slot_base_off = self.slot * self.ring.layout.slot_stride;
        for (self.ring.ranks) |*rb| {
            if (!rb.dirty) continue;
            if (rb.is_pinned) {
                any_pinned = true;
                stats.pinned_ranks += 1;
            } else {
                const lo = rb.dirty_lo;
                const hi = rb.dirty_hi;
                if (hi > lo) {
                    try device.copyH2D(rb.buf, slot_base_off + lo, rb.stage[lo..hi]);
                    stats.fallback_copy_h2d_calls += 1;
                }
            }
        }
        if (any_pinned) {
            releaseHostStoreFence();
            stats.fences_emitted = 1;
            self.ring.total_pinned_commits += 1;
        }
        self.ring.total_commits += 1;
        self.ring.total_fallback_h2d += stats.fallback_copy_h2d_calls;
        return stats;
    }
};

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const MockHal = struct {
    allocator: std.mem.Allocator,
    allow_pinned: bool = true,
    next_handle: u64 = 1,
    alloc_calls: usize = 0,
    free_calls: usize = 0,
    copy_h2d_calls: usize = 0,
    copy_d2h_calls: usize = 0,
    backing: std.AutoHashMapUnmanaged(u64, []u8) = .empty,

    fn deinit(self: *MockHal) void {
        var it = self.backing.valueIterator();
        while (it.next()) |slice_ptr| {
            self.allocator.free(slice_ptr.*);
        }
        self.backing.deinit(self.allocator);
    }

    fn asDevice(self: *MockHal) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    fn fromCtx(ctx: *anyopaque) *MockHal {
        return @ptrCast(@alignCast(ctx));
    }

    fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
        return error.Unsupported;
    }
    fn deinitFn(_: *anyopaque) void {}
    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        if (kind == .host_pinned and !self.allow_pinned) return error.Unsupported;
        const mem = self.allocator.alloc(u8, bytes) catch return error.OutOfMemory;
        @memset(mem, 0);
        const h = self.next_handle;
        self.next_handle += 1;
        self.backing.put(self.allocator, h, mem) catch {
            self.allocator.free(mem);
            return error.OutOfMemory;
        };
        self.alloc_calls += 1;
        const va: u64 = 0x1_0000_0000 + h * 0x100_0000;
        return .{
            .va = va,
            .size = bytes,
            .handle = h,
            .host_ptr = if (kind == .host_pinned) mem.ptr else null,
            .kind = kind,
            .dev_idx = dev,
        };
    }
    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }
    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = fromCtx(ctx);
        self.free_calls += 1;
        if (self.backing.fetchRemove(buf.handle)) |kv| {
            self.allocator.free(kv.value);
        }
    }
    fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
        return error.Unsupported;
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
    fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
        return error.Unsupported;
    }
    fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
        return error.Unsupported;
    }
    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
    fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
        return error.Unsupported;
    }
    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
        return error.Unsupported;
    }
    fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
        return true;
    }
    fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
        return error.Unsupported;
    }
    fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
        return error.Unsupported;
    }
    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        const self = fromCtx(ctx);
        const mem = self.backing.get(buf.handle) orelse return error.InvalidGpu;
        if (offset + src.len > mem.len) return error.OutOfMemory;
        @memcpy(mem[offset .. offset + src.len], src);
        self.copy_h2d_calls += 1;
    }
    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        const self = fromCtx(ctx);
        const mem = self.backing.get(buf.handle) orelse return error.InvalidGpu;
        if (offset + dst.len > mem.len) return error.OutOfMemory;
        @memcpy(dst, mem[offset .. offset + dst.len]);
        self.copy_d2h_calls += 1;
    }
    fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
        return error.Unsupported;
    }
    fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
    fn simdCount(_: *anyopaque, _: u32) u32 {
        return 0;
    }
    fn gfxTarget(_: *anyopaque, _: u32) u32 {
        return hal.CPU_GFX_TARGET;
    }
    fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
        return error.Unsupported;
    }
    fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
        return error.Unsupported;
    }
    fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
        return error.Unsupported;
    }

    const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = deinitFn,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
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
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .replayGraph = replayGraph,
    };
};

test "PinnedMetaRing coalesces multi-rank multi-field uploads with 0 copyH2D and 1 fence" {
    var mock = MockHal{ .allocator = std.testing.allocator, .allow_pinned = true };
    defer mock.deinit();
    const dev = mock.asDevice();

    var lb = LayoutBuilder{};
    const f_toks = try lb.addArray(u32, 16, 64);
    const f_pos = try lb.addArray(u32, 8, 64);
    const f_seq_ids = try lb.addArray(u32, 8, 64);
    const f_out = try lb.addArray(u32, 16, 64);
    const layout = try lb.finish(256);

    try std.testing.expectEqual(@as(usize, 0), f_toks.offset);
    try std.testing.expectEqual(@as(usize, 64), f_pos.offset);
    try std.testing.expectEqual(@as(usize, 128), f_seq_ids.offset);
    try std.testing.expectEqual(@as(usize, 192), f_out.offset);
    try std.testing.expectEqual(@as(usize, 256), layout.slot_stride);

    const devs = [_]u32{ 0, 1, 2, 3 };
    var ring = try PinnedMetaRing.init(std.testing.allocator, dev, &devs, layout, 2);
    defer ring.deinit(dev);

    try std.testing.expect(ring.allRanksPinned());
    try std.testing.expectEqual(@as(usize, 4), mock.alloc_calls);

    // Slot 0 and slot 1 VAs must be strictly disjoint by slot_stride on every rank.
    for (0..4) |r| {
        const va0 = try ring.slotVa(r, 0);
        const va1 = try ring.slotVa(r, 1);
        try std.testing.expectEqual(layout.slot_stride, @as(usize, @intCast(va1 - va0)));
        try std.testing.expectEqual(va0 + f_pos.offset, try ring.fieldVa(r, 0, f_pos));
    }

    // Write 3 fields across all 4 ranks into slot 0 -> 0 copyH2D, 1 single fence.
    const toks = [_]u32{ 101, 202, 303, 404 };
    const pos = [_]u32{ 12, 34, 56, 78 };
    const seqs = [_]u32{ 0, 1, 2, 3 };
    var batch = try ring.beginSlot(0);
    try batch.broadcastSlice(u32, f_toks, &toks);
    try batch.broadcastSlice(u32, f_pos, &pos);
    try batch.broadcastSlice(u32, f_seq_ids, &seqs);
    const stats = try batch.commit(dev);

    try std.testing.expectEqual(@as(usize, 4), stats.pinned_ranks);
    try std.testing.expectEqual(@as(usize, 0), stats.fallback_copy_h2d_calls);
    try std.testing.expectEqual(@as(usize, 1), stats.fences_emitted);
    try std.testing.expectEqual(@as(usize, 0), mock.copy_h2d_calls);

    // Verify zero-copy readback from pinned memory (0 copyD2H calls) across all ranks.
    for (0..4) |r| {
        var got_toks: [4]u32 = undefined;
        var got_pos: [4]u32 = undefined;
        var got_seqs: [4]u32 = undefined;
        try ring.readSlice(dev, u32, r, 0, f_toks, &got_toks);
        try ring.readSlice(dev, u32, r, 0, f_pos, &got_pos);
        try ring.readSlice(dev, u32, r, 0, f_seq_ids, &got_seqs);
        try std.testing.expectEqualSlices(u32, &toks, &got_toks);
        try std.testing.expectEqualSlices(u32, &pos, &got_pos);
        try std.testing.expectEqualSlices(u32, &seqs, &got_seqs);
    }
    try std.testing.expectEqual(@as(usize, 0), mock.copy_d2h_calls);
}

test "PinnedMetaRing enforces double-buffered io_slot ownership and isolates slot 0 from slot 1" {
    var mock = MockHal{ .allocator = std.testing.allocator, .allow_pinned = true };
    defer mock.deinit();
    const dev = mock.asDevice();

    var lb = LayoutBuilder{};
    const f_toks = try lb.addArray(u32, 8, 64);
    const layout = try lb.finish(128);

    var ring = try PinnedMetaRing.init(std.testing.allocator, dev, &.{ 0, 1 }, layout, 2);
    defer ring.deinit(dev);

    const s0_toks = [_]u32{ 11, 22, 33, 44 };
    var b0 = try ring.beginSlot(0);
    try b0.broadcastSlice(u32, f_toks, &s0_toks);
    _ = try b0.commit(dev);
    try ring.markSlotInflight(0);

    // Overwriting in-flight slot 0 must fail closed; double-marking must also fail.
    try std.testing.expectError(error.SlotInFlight, ring.beginSlot(0));
    try std.testing.expectError(error.SlotInFlight, ring.markSlotInflight(0));

    // Slot 1 remains completely independent and writable while slot 0 is in flight.
    const s1_toks = [_]u32{ 99, 88, 77, 66 };
    var b1 = try ring.beginSlot(1);
    try b1.broadcastSlice(u32, f_toks, &s1_toks);
    _ = try b1.commit(dev);
    try ring.markSlotInflight(1);

    // Slot 0 contents are completely untouched by slot 1 writes.
    var got0: [4]u32 = undefined;
    var got1: [4]u32 = undefined;
    try ring.readSlice(dev, u32, 0, 0, f_toks, &got0);
    try ring.readSlice(dev, u32, 0, 1, f_toks, &got1);
    try std.testing.expectEqualSlices(u32, &s0_toks, &got0);
    try std.testing.expectEqualSlices(u32, &s1_toks, &got1);

    // Retiring slot 0 unlocks it for reuse while slot 1 stays pinned.
    try ring.markSlotRetired(0);
    try std.testing.expect(!ring.isSlotInflight(0));
    try std.testing.expect(ring.isSlotInflight(1));
    var b0_reuse = try ring.beginSlot(0);
    try b0_reuse.writeValue(u32, 0, f_toks, 777);
    _ = try b0_reuse.commit(dev);
    try ring.markSlotRetired(1);
}

test "PinnedMetaRing non-pinned fallback coalesces multiple fields into 1 copyH2D per rank" {
    var mock = MockHal{ .allocator = std.testing.allocator, .allow_pinned = false };
    defer mock.deinit();
    const dev = mock.asDevice();

    var lb = LayoutBuilder{};
    const f_a = try lb.addArray(u32, 4, 16);
    const f_b = try lb.addArray(u32, 4, 16);
    const f_c = try lb.addValue(u64, 16);
    const layout = try lb.finish(64);

    var ring = try PinnedMetaRing.init(std.testing.allocator, dev, &.{ 0, 1 }, layout, 2);
    defer ring.deinit(dev);

    try std.testing.expect(!ring.allRanksPinned());

    const a_vals = [_]u32{ 1, 2, 3, 4 };
    const b_vals = [_]u32{ 5, 6, 7, 8 };
    var batch = try ring.beginSlot(1);
    try batch.broadcastSlice(u32, f_a, &a_vals);
    try batch.broadcastSlice(u32, f_b, &b_vals);
    try batch.writeValue(u64, 0, f_c, 0xCAFE_BABE_1234_5678);
    try batch.writeValue(u64, 1, f_c, 0xDEAD_BEEF_8765_4321);
    const stats = try batch.commit(dev);

    // 6 field writes across 2 ranks coalesced into exactly 2 copyH2D calls (1 per rank).
    try std.testing.expectEqual(@as(usize, 0), stats.pinned_ranks);
    try std.testing.expectEqual(@as(usize, 2), stats.fallback_copy_h2d_calls);
    try std.testing.expectEqual(@as(usize, 2), mock.copy_h2d_calls);
    try std.testing.expectEqual(@as(usize, 0), stats.fences_emitted);

    var got_a: [4]u32 = undefined;
    var got_b: [4]u32 = undefined;
    var got_c0: [1]u64 = undefined;
    var got_c1: [1]u64 = undefined;
    try ring.readSlice(dev, u32, 0, 1, f_a, &got_a);
    try ring.readSlice(dev, u32, 1, 1, f_b, &got_b);
    try ring.readSlice(dev, u64, 0, 1, f_c, &got_c0);
    try ring.readSlice(dev, u64, 1, 1, f_c, &got_c1);
    try std.testing.expectEqualSlices(u32, &a_vals, &got_a);
    try std.testing.expectEqualSlices(u32, &b_vals, &got_b);
    try std.testing.expectEqual(@as(u64, 0xCAFE_BABE_1234_5678), got_c0[0]);
    try std.testing.expectEqual(@as(u64, 0xDEAD_BEEF_8765_4321), got_c1[0]);
    try std.testing.expectEqual(@as(usize, 4), mock.copy_d2h_calls);
}
