const std = @import("std");
const hal = @import("hal.zig");

pub const RawAqlPacket = [64]u8;

pub const PatchKind = enum(u8) {
    pos_u32,
    seq_len_u32,
    rand_f32,
};

pub const PatchSlot = struct {
    kernarg_off: u32,
    seq_idx: u16,
    kind: PatchKind,
};

pub const FallbackOp = union(enum) {
    kernel: struct {
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        ka_off: u32,
        ka_len: u32,
        opts: hal.DispatchOpts,
    },
    barrier: struct {
        dep_count: u8,
        deps: [5]hal.Signal,
    },
};

/// Reusable native KFD AQL command graph: records raw 64-byte AQL packets
/// and pinned host kernarg slices once, then replays them in a single queue
/// write + single doorbell ring (`O(1)` host dispatch overhead).
pub const AqlGraph = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    kernarg_buf: hal.GpuBuf,
    kernarg_pos: usize = 0,
    kernarg_cap: usize,
    packets: std.ArrayList(RawAqlPacket) = .empty,
    patches: std.ArrayList(PatchSlot) = .empty,
    fallback_ops: std.ArrayList(FallbackOp) = .empty,
    last_is_barrier_safe: bool = true,
    last_ka_off: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        ka_capacity: usize,
    ) hal.Error!AqlGraph {
        const cap = std.mem.alignForward(usize, @max(ka_capacity, 4096), 4096);
        const ka_buf = try device.allocMem(dev_idx, cap, .host_pinned);
        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .kernarg_buf = ka_buf,
            .kernarg_cap = @intCast(ka_buf.size),
        };
    }

    pub fn deinit(self: *AqlGraph) void {
        self.packets.deinit(self.allocator);
        self.patches.deinit(self.allocator);
        self.fallback_ops.deinit(self.allocator);
        self.device.freeMem(self.kernarg_buf);
    }

    pub fn reset(self: *AqlGraph) void {
        self.kernarg_pos = 0;
        self.packets.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.fallback_ops.clearRetainingCapacity();
        self.last_is_barrier_safe = true;
        self.last_ka_off = 0;
    }

    pub fn allocKernarg(self: *AqlGraph, size: usize) hal.Error!usize {
        const aligned_sz = (size + 63) & ~@as(usize, 63);
        if (self.kernarg_pos + aligned_sz > self.kernarg_cap) {
            return error.OutOfMemory;
        }
        const off = self.kernarg_pos;
        self.kernarg_pos += aligned_sz;
        return off;
    }

    pub fn recordPatch(self: *AqlGraph, seq_idx: u16, field_byte_offset: usize, kind: PatchKind) hal.Error!void {
        const off = @as(usize, self.last_ka_off) + field_byte_offset;
        if (off + 4 > self.kernarg_cap) return error.OutOfMemory;
        self.patches.append(self.allocator, .{
            .kernarg_off = @intCast(off),
            .seq_idx = seq_idx,
            .kind = kind,
        }) catch return error.OutOfMemory;
    }

    pub fn applyPatches(self: *const AqlGraph, pos_per_seq: []const u32, rand_per_seq: []const f32) void {
        const hp = self.kernarg_buf.host_ptr orelse return;
        applyPatchesToSlice(hp, self.patches.items, pos_per_seq, rand_per_seq);
    }
};

pub fn applyPatchesToSlice(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    rand_per_seq: []const f32,
) void {
    if (patches.len == 0) return;
    for (patches) |slot| {
        const si: usize = slot.seq_idx;
        switch (slot.kind) {
            .pos_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], pos_per_seq[si], .little),
            .seq_len_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], pos_per_seq[si] + 1, .little),
            .rand_f32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], @bitCast(rand_per_seq[si]), .little),
        }
    }
    if (@import("builtin").cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

test "aql_graph kernarg allocation, patching, and reset" {
    var backing: [512]u8 align(64) = @splat(0);
    var ka_pos: usize = 0;
    const allocFn = struct {
        fn next(pos: *usize, cap: usize, sz: usize) hal.Error!usize {
            const aligned = (sz + 63) & ~@as(usize, 63);
            if (pos.* + aligned > cap) return error.OutOfMemory;
            const o = pos.*;
            pos.* += aligned;
            return o;
        }
    }.next;

    const off0 = try allocFn(&ka_pos, backing.len, 100);
    try std.testing.expectEqual(@as(usize, 0), off0);
    try std.testing.expectEqual(@as(usize, 128), ka_pos);

    const off1 = try allocFn(&ka_pos, backing.len, 256);
    try std.testing.expectEqual(@as(usize, 128), off1);
    try std.testing.expectEqual(@as(usize, 384), ka_pos);

    try std.testing.expectError(error.OutOfMemory, allocFn(&ka_pos, backing.len, 129));

    const patches = [_]PatchSlot{
        .{ .kernarg_off = 12, .seq_idx = 0, .kind = .pos_u32 },
        .{ .kernarg_off = 16, .seq_idx = 0, .kind = .seq_len_u32 },
        .{ .kernarg_off = @intCast(off1 + 8), .seq_idx = 1, .kind = .rand_f32 },
    };
    const positions = [_]u32{ 41, 99 };
    const rands = [_]f32{ 0.125, 0.75 };
    applyPatchesToSlice(&backing, &patches, &positions, &rands);

    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[12..16], .little));
    try std.testing.expectEqual(@as(u32, 42), std.mem.readInt(u32, backing[16..20], .little));
    const got_rand: f32 = @bitCast(std.mem.readInt(u32, backing[off1 + 8 ..][0..4], .little));
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), got_rand, 1e-6);

    // Simulate reset + reuse
    ka_pos = 0;
    const off_reset = try allocFn(&ka_pos, backing.len, 64);
    try std.testing.expectEqual(@as(usize, 0), off_reset);
}
