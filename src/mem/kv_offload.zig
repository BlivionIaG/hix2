const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../hal/hal.zig");
const vpage = @import("vpage.zig");
const KvPagerMod = @import("kv_pager.zig");

pub const KvOffloadConfig = struct {
    dev_idx: u32 = 0,
    block_bytes: usize,
    num_tracked_layers: usize,
    num_ram_slots: usize,
    disk_path: ?[]const u8 = null,
    disk_fd: ?linux.fd_t = null,
    max_disk_slots: usize = 0,
};

pub const KvOffloadStats = struct {
    demotions_d2h: u64 = 0,
    promotions_h2d: u64 = 0,
    spills_to_disk: u64 = 0,
    loads_from_disk: u64 = 0,
    seq_swaps_out: u64 = 0,
    seq_swaps_in: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_disk_write: u64 = 0,
    bytes_disk_read: u64 = 0,
};

pub const PendingBatch = struct {
    sig: hal.Signal,
    slot_count: usize,
};

pub const SwappedSeq = struct {
    num_blocks: usize = 0,
    slots: []u32 = &.{},
    tiers: []vpage.Tier = &.{},
};

/// 3-tier KV-cache offload store (VRAM <-> Pinned Host RAM <-> Disk) backed by `q_copy` async DMA
/// and hardware cross-queue barriers on `q_compute`. Each slot stores one block-set across all
/// tracked full-attention layers (`num_tracked_layers * block_bytes`, 256 B aligned).
pub const KvOffloadStore = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    dev_idx: u32,
    block_bytes: usize,
    num_tracked_layers: usize,
    slot_bytes: usize,
    num_ram_slots: usize,
    max_disk_slots: usize,

    ram_buf: ?hal.GpuBuf = null,
    host_ram_emu: ?[]u8 = null,
    emu_layer_vram: ?[][]u8 = null,

    disk_fd: ?linux.fd_t = null,
    owns_disk_fd: bool = false,
    owned_disk_path_z: ?[:0]u8 = null,

    ram_free: []u32,
    ram_free_len: usize,
    disk_free: []u32,
    disk_free_len: usize,

    pending_batches: std.ArrayList(PendingBatch) = .empty,
    pending_slots: std.ArrayList(u32) = .empty,
    stats: KvOffloadStats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        cfg: KvOffloadConfig,
    ) !KvOffloadStore {
        if (cfg.block_bytes == 0 or (cfg.block_bytes & 15) != 0) return error.InvalidAlignment;
        if (cfg.num_tracked_layers == 0 or cfg.num_ram_slots == 0) return error.InvalidArgs;
        if (device != null and q_copy == null) return error.InvalidGpu;

        const slot_bytes = std.mem.alignForward(usize, cfg.num_tracked_layers * cfg.block_bytes, 256);
        var fd_opt: ?linux.fd_t = cfg.disk_fd;
        var owns_fd = false;
        var path_z_opt: ?[:0]u8 = null;
        errdefer {
            if (owns_fd) {
                if (fd_opt) |fd| _ = linux.close(fd);
            }
            if (path_z_opt) |pz| {
                _ = linux.unlink(pz.ptr);
                allocator.free(pz);
            }
        }
        if (fd_opt == null) {
            if (cfg.disk_path) |dp| {
                const pz = try allocator.allocSentinel(u8, dp.len, 0);
                path_z_opt = pz;
                @memcpy(pz, dp);
                const rc = linux.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
                if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
                fd_opt = @intCast(rc);
                owns_fd = true;
            }
        }

        const has_disk = (fd_opt != null);
        const max_disk: usize = if (has_disk)
            (if (cfg.max_disk_slots > 0) cfg.max_disk_slots else @max(cfg.num_ram_slots * 4, 256))
        else
            0;

        const ram_free = try allocator.alloc(u32, cfg.num_ram_slots);
        errdefer allocator.free(ram_free);
        for (0..cfg.num_ram_slots) |i| {
            ram_free[i] = @intCast(cfg.num_ram_slots - 1 - i);
        }

        const disk_free = try allocator.alloc(u32, max_disk);
        errdefer allocator.free(disk_free);
        for (0..max_disk) |i| {
            disk_free[i] = @intCast(max_disk - 1 - i);
        }

        var ram_buf_opt: ?hal.GpuBuf = null;
        var host_ram_emu_opt: ?[]u8 = null;
        const ram_total_bytes = cfg.num_ram_slots * slot_bytes;
        if (device) |dev| {
            ram_buf_opt = try dev.allocMem(cfg.dev_idx, ram_total_bytes, .host_pinned);
        } else {
            const emu = try allocator.alloc(u8, ram_total_bytes);
            @memset(emu, 0);
            host_ram_emu_opt = emu;
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .dev_idx = cfg.dev_idx,
            .block_bytes = cfg.block_bytes,
            .num_tracked_layers = cfg.num_tracked_layers,
            .slot_bytes = slot_bytes,
            .num_ram_slots = cfg.num_ram_slots,
            .max_disk_slots = max_disk,
            .ram_buf = ram_buf_opt,
            .host_ram_emu = host_ram_emu_opt,
            .disk_fd = fd_opt,
            .owns_disk_fd = owns_fd,
            .owned_disk_path_z = path_z_opt,
            .ram_free = ram_free,
            .ram_free_len = cfg.num_ram_slots,
            .disk_free = disk_free,
            .disk_free_len = max_disk,
        };
    }

    pub fn deinit(self: *KvOffloadStore) void {
        self.drainAll() catch {};
        self.pending_batches.deinit(self.allocator);
        self.pending_slots.deinit(self.allocator);
        if (self.owns_disk_fd) {
            if (self.disk_fd) |fd| _ = linux.close(fd);
        }
        if (self.owned_disk_path_z) |pz| {
            _ = linux.unlink(pz.ptr);
            self.allocator.free(pz);
        }
        if (self.device) |dev| {
            if (self.ram_buf) |rb| dev.freeMem(rb);
        } else {
            if (self.host_ram_emu) |hr| self.allocator.free(hr);
        }
        self.allocator.free(self.disk_free);
        self.allocator.free(self.ram_free);
    }

    pub fn attachHostEmuVram(self: *KvOffloadStore, layer_bufs: [][]u8) void {
        self.emu_layer_vram = layer_bufs;
    }

    pub fn hasDisk(self: *const KvOffloadStore) bool {
        return self.disk_fd != null and self.max_disk_slots > 0;
    }

    pub fn freeRamSlots(self: *const KvOffloadStore) usize {
        return self.ram_free_len;
    }

    pub fn freeDiskSlots(self: *const KvOffloadStore) usize {
        return self.disk_free_len;
    }

    pub fn ramSlotVa(self: *const KvOffloadStore, slot: u32) u64 {
        std.debug.assert(slot < self.num_ram_slots);
        const off = @as(u64, slot) * self.slot_bytes;
        if (self.ram_buf) |rb| return rb.va + off;
        return @intFromPtr(self.host_ram_emu.?.ptr) + off;
    }

    pub fn ramSlotSlice(self: *KvOffloadStore, slot: u32) ?[]u8 {
        if (slot >= self.num_ram_slots) return null;
        const off = @as(usize, slot) * self.slot_bytes;
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.slot_bytes];
        }
        if (self.host_ram_emu) |hr| return hr[off .. off + self.slot_bytes];
        return null;
    }

    fn reclaimFrontBatch(self: *KvOffloadStore, dev: hal.DeviceHAL) void {
        const batch = self.pending_batches.orderedRemove(0);
        for (0..batch.slot_count) |si| {
            self.freeRamSlot(self.pending_slots.items[si]);
        }
        if (batch.slot_count > 0) {
            const rem = self.pending_slots.items.len - batch.slot_count;
            std.mem.copyForwards(u32, self.pending_slots.items[0..rem], self.pending_slots.items[batch.slot_count..]);
            self.pending_slots.shrinkRetainingCapacity(rem);
        }
        dev.freeSignal(self.dev_idx, batch.sig);
    }

    pub fn pollCompletions(self: *KvOffloadStore) void {
        const dev = self.device orelse return;
        while (self.pending_batches.items.len > 0) {
            if (!dev.pollSignal(&self.pending_batches.items[0].sig)) break;
            self.reclaimFrontBatch(dev);
        }
    }

    pub fn drainAll(self: *KvOffloadStore) !void {
        const dev = self.device orelse return;
        const q = self.q_copy orelse return error.InvalidGpu;
        while (self.pending_batches.items.len > 0) {
            try dev.waitSignal(q, &self.pending_batches.items[0].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
    }

    pub fn allocRamSlot(self: *KvOffloadStore) !u32 {
        self.pollCompletions();
        if (self.ram_free_len == 0 and self.pending_batches.items.len > 0) {
            if (self.device) |dev| {
                const q = self.q_copy orelse return error.InvalidGpu;
                try dev.waitSignal(q, &self.pending_batches.items[0].sig, 30_000_000_000);
                self.reclaimFrontBatch(dev);
            }
        }
        if (self.ram_free_len == 0) return error.OutOfMemory;
        self.ram_free_len -= 1;
        return self.ram_free[self.ram_free_len];
    }

    pub fn freeRamSlot(self: *KvOffloadStore, slot: u32) void {
        if (slot == vpage.NONE or slot >= self.num_ram_slots) return;
        std.debug.assert(self.ram_free_len < self.num_ram_slots);
        self.ram_free[self.ram_free_len] = slot;
        self.ram_free_len += 1;
    }

    pub fn allocDiskSlot(self: *KvOffloadStore) !u32 {
        if (!self.hasDisk() or self.disk_free_len == 0) return error.OutOfMemory;
        self.disk_free_len -= 1;
        return self.disk_free[self.disk_free_len];
    }

    pub fn freeDiskSlot(self: *KvOffloadStore, slot: u32) void {
        if (slot == vpage.NONE or slot >= self.max_disk_slots) return;
        std.debug.assert(self.disk_free_len < self.max_disk_slots);
        self.disk_free[self.disk_free_len] = slot;
        self.disk_free_len += 1;
    }

    /// Copies one block-set (`layers.len * block_bytes`) from VRAM to a newly allocated
    /// pinned Host RAM slot via `q_copy`, waiting for D2H completion before caller frees VRAM.
    pub fn offloadBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
    ) !u32 {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            const dst_base = self.ramSlotVa(rslot);
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes;
                const dst_va = dst_base + @as(u64, fi) * self.block_bytes;
                try dev.submitCopyAsync(q, dst_va, src_va, self.block_bytes, null);
            }
            var sig = try dev.allocSignal(self.dev_idx);
            defer dev.freeSignal(self.dev_idx, sig);
            try dev.submitBarrier(q, &.{}, &sig);
            try dev.waitSignal(q, &sig, 30_000_000_000);
        } else {
            const emu = self.emu_layer_vram orelse return error.Unsupported;
            const dst_base = self.ramSlotSlice(rslot) orelse return error.Unsupported;
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                const dst = dst_base[fi * self.block_bytes ..][0..self.block_bytes];
                @memcpy(dst, src);
            }
        }

        self.stats.demotions_d2h += 1;
        self.stats.bytes_d2h += layers.len * self.block_bytes;
        return rslot;
    }

    pub fn spillRamToDisk(self: *KvOffloadStore, ram_slot: u32) !u32 {
        const fd = self.disk_fd orelse return error.Unsupported;
        const rslice = self.ramSlotSlice(ram_slot) orelse return error.InvalidArgs;
        const dslot = try self.allocDiskSlot();
        errdefer self.freeDiskSlot(dslot);

        const off = @as(u64, dslot) * self.slot_bytes;
        try vpage.pwriteExactFd(fd, rslice, off);
        self.freeRamSlot(ram_slot);
        self.stats.spills_to_disk += 1;
        self.stats.bytes_disk_write += self.slot_bytes;
        return dslot;
    }

    pub fn stageDiskToRam(self: *KvOffloadStore, disk_slot: u32) !u32 {
        const fd = self.disk_fd orelse return error.Unsupported;
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const rslice = self.ramSlotSlice(rslot) orelse return error.Unsupported;

        const off = @as(u64, disk_slot) * self.slot_bytes;
        try util.common.preadExactFd(fd, rslice, off);
        self.freeDiskSlot(disk_slot);
        self.stats.loads_from_disk += 1;
        self.stats.bytes_disk_read += self.slot_bytes;
        return rslot;
    }

    /// Enqueues async H2D restoration of one block-set from `ram_slot` into VRAM on `q_copy`.
    /// Must be followed by `finishPromoteBatch` before `q_compute` reads the restored blocks.
    pub fn enqueuePromoteBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
        ram_slot: u32,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            const src_base = self.ramSlotVa(ram_slot);
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const dst_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes;
                const src_va = src_base + @as(u64, fi) * self.block_bytes;
                try dev.submitCopyAsync(q, dst_va, src_va, self.block_bytes, null);
            }
        } else {
            const emu = self.emu_layer_vram orelse return error.Unsupported;
            const src_base = self.ramSlotSlice(ram_slot) orelse return error.Unsupported;
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src = src_base[fi * self.block_bytes ..][0..self.block_bytes];
                const dst = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                @memcpy(dst, src);
            }
        }
        self.stats.promotions_h2d += 1;
        self.stats.bytes_h2d += layers.len * self.block_bytes;
    }

    /// Emits a zero-CPU-wait hardware barrier on `q_compute` after all queued `q_copy`
    /// H2D promotions and defers freeing `ram_slots` until the copy signal completes.
    pub fn finishPromoteBatch(
        self: *KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        ram_slots: []const u32,
    ) !void {
        if (ram_slots.len == 0) return;
        if (self.device) |dev| {
            const qc = self.q_copy orelse return error.InvalidGpu;
            const qcomp = q_compute orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.dev_idx);
            errdefer dev.freeSignal(self.dev_idx, sig);
            try dev.submitBarrier(qc, &.{}, &sig);
            try dev.submitBarrier(qcomp, &.{sig}, null);

            const prev_len = self.pending_slots.items.len;
            errdefer self.pending_slots.shrinkRetainingCapacity(prev_len);
            try self.pending_slots.appendSlice(self.allocator, ram_slots);
            try self.pending_batches.append(self.allocator, .{
                .sig = sig,
                .slot_count = ram_slots.len,
            });
        } else {
            for (ram_slots) |rs| self.freeRamSlot(rs);
        }
    }

    /// Swaps `num_blocks` of an active sequence's full-attention KV blocks out of VRAM into
    /// Host RAM (spilling to Disk if RAM fills and disk is enabled), then frees `seq_idx` VRAM.
    pub fn offloadSeqToRam(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        seq_idx: usize,
        num_blocks: usize,
    ) !SwappedSeq {
        std.debug.assert(layers.len == self.num_tracked_layers);
        if (num_blocks == 0) return .{};

        const slots = try allocator.alloc(u32, num_blocks);
        errdefer allocator.free(slots);
        @memset(slots, vpage.NONE);

        const tiers = try allocator.alloc(vpage.Tier, num_blocks);
        errdefer allocator.free(tiers);
        @memset(tiers, .none);

        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |i| {
                if (slots[i] == vpage.NONE) continue;
                switch (tiers[i]) {
                    .ram => self.freeRamSlot(slots[i]),
                    .disk => self.freeDiskSlot(slots[i]),
                    else => {},
                }
            }
        }

        for (0..num_blocks) |lb| {
            const rslot = self.allocRamSlot() catch |err| blk: {
                if (err != error.OutOfMemory or !self.hasDisk()) return err;
                // Wait for any D2H queued so far before spilling a previously saved block.
                if (self.device) |dev| {
                    const q = self.q_copy orelse return error.InvalidGpu;
                    var flush_sig = try dev.allocSignal(self.dev_idx);
                    defer dev.freeSignal(self.dev_idx, flush_sig);
                    try dev.submitBarrier(q, &.{}, &flush_sig);
                    try dev.waitSignal(q, &flush_sig, 30_000_000_000);
                }
                var spilled = false;
                var picked: u32 = 0;
                for (0..lb) |j| {
                    if (tiers[j] == .ram) {
                        const ds = try self.spillRamToDisk(slots[j]);
                        slots[j] = ds;
                        tiers[j] = .disk;
                        picked = try self.allocRamSlot();
                        spilled = true;
                        break;
                    }
                }
                if (!spilled) return err;
                break :blk picked;
            };
            slots[lb] = rslot;
            tiers[lb] = .ram;
            allocated = lb + 1;

            if (self.device) |dev| {
                const q = self.q_copy orelse return error.InvalidGpu;
                const dst_base = self.ramSlotVa(rslot);
                for (layers, 0..) |fv, fi| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (lb >= max_l) return error.OutOfMemory;
                    const pb = pager.host_tables[fv][seq_idx * max_l + lb];
                    if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                    const src_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes;
                    try dev.submitCopyAsync(q, dst_base + @as(u64, fi) * self.block_bytes, src_va, self.block_bytes, null);
                }
            } else {
                const emu = self.emu_layer_vram orelse return error.Unsupported;
                const dst_base = self.ramSlotSlice(rslot) orelse return error.Unsupported;
                for (layers, 0..) |fv, fi| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (lb >= max_l) return error.OutOfMemory;
                    const pb = pager.host_tables[fv][seq_idx * max_l + lb];
                    if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                    const src = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                    const dst = dst_base[fi * self.block_bytes ..][0..self.block_bytes];
                    @memcpy(dst, src);
                }
            }
            self.stats.demotions_d2h += 1;
            self.stats.bytes_d2h += layers.len * self.block_bytes;
        }

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.dev_idx);
            defer dev.freeSignal(self.dev_idx, sig);
            try dev.submitBarrier(q, &.{}, &sig);
            try dev.waitSignal(q, &sig, 30_000_000_000);
        }

        pager.freeSequence(seq_idx);
        self.stats.seq_swaps_out += 1;
        return .{ .num_blocks = num_blocks, .slots = slots, .tiers = tiers };
    }

    /// Restores a previously swapped-out sequence back into fresh VRAM blocks via async H2D
    /// followed by a single hardware cross-queue barrier on `q_compute`.
    pub fn restoreSeqFromRam(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        swapped: *SwappedSeq,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers);
        if (swapped.num_blocks == 0) {
            if (swapped.slots.len > 0) allocator.free(swapped.slots);
            if (swapped.tiers.len > 0) allocator.free(swapped.tiers);
            swapped.* = .{};
            return;
        }

        var phys_tmp: [64]u32 = undefined;
        std.debug.assert(layers.len <= phys_tmp.len);
        var ram_slots = std.ArrayList(u32).empty;
        defer ram_slots.deinit(allocator);

        for (0..swapped.num_blocks) |lb| {
            var rslot = swapped.slots[lb];
            if (swapped.tiers[lb] == .disk) {
                rslot = try self.stageDiskToRam(rslot);
                swapped.slots[lb] = rslot;
                swapped.tiers[lb] = .ram;
            }
            for (layers, 0..) |fv, fi| {
                phys_tmp[fi] = try pager.ensureSlot(seq_idx, fv, lb * KvPagerMod.BLOCK_SIZE);
            }
            try self.enqueuePromoteBlockSet(pager, layers, phys_tmp[0..layers.len], rslot);
            try ram_slots.append(allocator, rslot);
            swapped.tiers[lb] = .none;
        }

        try self.finishPromoteBatch(q_compute, ram_slots.items);
        self.stats.seq_swaps_in += 1;

        allocator.free(swapped.slots);
        allocator.free(swapped.tiers);
        swapped.* = .{};
    }

    pub fn freeSwappedSeq(self: *KvOffloadStore, allocator: std.mem.Allocator, swapped: *SwappedSeq) void {
        for (0..swapped.num_blocks) |i| {
            if (swapped.slots[i] == vpage.NONE) continue;
            switch (swapped.tiers[i]) {
                .ram => self.freeRamSlot(swapped.slots[i]),
                .disk => self.freeDiskSlot(swapped.slots[i]),
                else => {},
            }
        }
        if (swapped.slots.len > 0) allocator.free(swapped.slots);
        if (swapped.tiers.len > 0) allocator.free(swapped.tiers);
        swapped.* = .{};
    }
};

fn testFillBlock(buf: []u8, layer_idx: usize, block_id: usize, tag: u32) void {
    const words: [*]u32 = @ptrCast(@alignCast(buf.ptr));
    for (0..buf.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + block_id * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        words[i] = x ^ (x >> 13);
    }
}

fn testExpectBlock(buf: []const u8, layer_idx: usize, block_id: usize, tag: u32) !void {
    const words: [*]const u32 = @ptrCast(@alignCast(buf.ptr));
    for (0..buf.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + block_id * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        try std.testing.expectEqual(x ^ (x >> 13), words[i]);
    }
}

test "RadixTree + KvOffloadStore VRAM->RAM->VRAM prefix roundtrip is bit-exact with zero leaks" {
    const RadixMod = @import("radix_tree.zig");
    const allocator = std.testing.allocator;

    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 6, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 6 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(200 + i);
    try pager.ensureRangeAllLayers(0, 0, 64);

    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x1111);
        }
    }

    _ = try tree.insertFromSeq(&pager, 0, &prompt, 3);
    pager.freeSequence(0);

    // Demote all 4 blocks to RAM -> all 6 VRAM blocks become free!
    const dem = try tree.demoteLruToOffload(&pager, &store, 4);
    try std.testing.expectEqual(@as(usize, 4), dem);
    try std.testing.expectEqual(@as(usize, 4), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 0), store.freeRamSlots());

    // Overwrite all VRAM blocks with poison
    for (layer_vram) |b| @memset(b, 0xA5);

    // Promote back to seq 1 via bindPrefixWithOffload
    const mr = try tree.bindPrefixWithOffload(&pager, &store, null, 1, &prompt, null);
    try std.testing.expectEqual(@as(usize, 4), mr.matched_blocks);
    try std.testing.expectEqual(@as(?u32, 3), mr.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][1 * max_l + lb];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x1111);
        }
    }

    pager.freeSequence(1);
    const evicted = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 4), evicted);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(3));
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());
}

test "RadixTree + KvOffloadStore 3-tier VRAM->RAM->Disk->RAM->VRAM spill & reload" {
    const RadixMod = @import("radix_tree.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kv_offload_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 8, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 8 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    // Only 2 RAM slots, 6 cached blocks -> 4 spills to disk!
    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 2,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(900 + i);
    try pager.ensureRangeAllLayers(0, 0, 96);

    for (0..6) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x3333);
        }
    }
    _ = try tree.insertFromSeq(&pager, 0, &prompt, null);
    pager.freeSequence(0);

    const dem = try tree.demoteLruToOffload(&pager, &store, 6);
    try std.testing.expectEqual(@as(usize, 6), dem);
    try std.testing.expectEqual(@as(usize, 2), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 4), tree.offloaded_disk_blocks);
    try std.testing.expectEqual(@as(u64, 4), store.stats.spills_to_disk);
    try std.testing.expectEqual(@as(usize, 8), pager.freeBlocksRemaining(0));

    for (layer_vram) |b| @memset(b, 0x5A);

    const mr = try tree.bindPrefixWithOffload(&pager, &store, null, 1, &prompt, null);
    try std.testing.expectEqual(@as(usize, 6), mr.matched_blocks);
    try std.testing.expect(store.stats.loads_from_disk >= 4);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_disk_blocks);

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..6) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][1 * max_l + lb];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x3333);
        }
    }

    pager.freeSequence(1);
    _ = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 8), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 2), store.freeRamSlots());
    try std.testing.expectEqual(store.max_disk_slots, store.freeDiskSlots());
}

test "KvOffloadStore active sequence swap-out and swap-in preserves KV bit-exactly" {
    const allocator = std.testing.allocator;
    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 6, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 6 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    try pager.ensureRangeAllLayers(0, 0, 64);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x7777);
        }
    }

    var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, 4);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 0), store.freeRamSlots());

    for (layer_vram) |b| @memset(b, 0xFF);

    try store.restoreSeqFromRam(allocator, &pager, &tracked, null, 0, &swapped);
    try std.testing.expectEqual(@as(usize, 2), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb % max_l];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x7777);
        }
    }
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
}
