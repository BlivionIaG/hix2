const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const cfg = @import("../model/inkling2_config.zig").Inkling2Config;
const ArenaMod = @import("arena.zig");

pub const NUM_VISITS: usize = abi.HIX2_NUM_VISITS;
pub const BLOCK_SIZE: usize = abi.HIX2_KV_BLOCK_SIZE;
pub const SPLIT_KV: usize = abi.HIX2_SPLIT_KV;
pub const TAP_NONE: u32 = abi.HIX2_TAP_NONE;

pub const KvCacheMode = enum(u32) {
    fp16 = abi.HIX2_KV_MODE_FP16,
    int8_per32 = abi.HIX2_KV_MODE_INT8_PER32,
};

pub const VisitScheduleEntry = struct {
    visit_idx: u8,
    layer_idx: u8,
    pass_idx: u8,
    is_sliding: bool,
    is_boundary: bool,
    is_loop: bool,
    has_msgs: bool,
    tap_slot: u32,
    window: u32,
};

pub const VISIT_TABLE: [NUM_VISITS]VisitScheduleEntry = blk: {
    @setEvalBranchQuota(20_000);
    var table: [NUM_VISITS]VisitScheduleEntry = undefined;
    var v: usize = 0;

    // 1. Pre-loop layers 0..5 (pass 0)
    for (0..cfg.loop_start) |l| {
        table[v] = makeVisitEntry(v, l, 0, false);
        v += 1;
    }
    // 2. Looped core layers 6..17 x 3 passes
    for (0..cfg.loop_num_passes) |p| {
        for (cfg.loop_start..cfg.loop_end) |l| {
            table[v] = makeVisitEntry(v, l, p, p > 0);
            v += 1;
        }
    }
    // 3. Post-loop layers 18..23 (pass 0)
    for (cfg.loop_end..cfg.num_hidden_layers) |l| {
        table[v] = makeVisitEntry(v, l, 0, false);
        v += 1;
    }
    std.debug.assert(v == NUM_VISITS);
    break :blk table;
};

fn makeVisitEntry(visit_idx: usize, layer_idx: usize, pass_idx: usize, has_msgs: bool) VisitScheduleEntry {
    const l32: u32 = @intCast(layer_idx);
    const is_sliding = cfg.isSlidingLayer(l32);
    const is_boundary = cfg.isBlockBoundary(l32);
    const is_loop = cfg.isLoopLayer(l32);
    var tap_slot: u32 = TAP_NONE;
    for (cfg.aux_hidden_state_layers, 0..) |tv, slot| {
        if (tv == visit_idx) {
            tap_slot = @intCast(slot);
            break;
        }
    }
    return .{
        .visit_idx = @intCast(visit_idx),
        .layer_idx = @intCast(layer_idx),
        .pass_idx = @intCast(pass_idx),
        .is_sliding = is_sliding,
        .is_boundary = is_boundary,
        .is_loop = is_loop,
        .has_msgs = has_msgs,
        .tap_slot = tap_slot,
        .window = if (is_sliding) cfg.sliding_window_size else 0,
    };
}

pub fn headRecordBytes(mode: KvCacheMode, head_dim: usize) usize {
    return switch (mode) {
        .fp16 => head_dim * 2,
        .int8_per32 => head_dim + 4 * (head_dim / 32),
    };
}

pub fn bytesPerBlock(mode: KvCacheMode, num_kv_heads: usize, head_dim: usize, block_size: usize) usize {
    return block_size * num_kv_heads * 2 * headRecordBytes(mode, head_dim);
}

pub const KvConvPager = struct {
    allocator: std.mem.Allocator,
    mode: KvCacheMode,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    block_bytes: usize,
    max_seq_len: usize,
    max_full_blocks_per_seq: usize,
    max_swa_blocks_per_seq: usize,
    blocks_per_visit: usize,
    num_seqs: usize,

    // Device slabs allocated inside a VramArena (zero steady-state HAL allocs)
    kv_pool_slices: [NUM_VISITS]ArenaMod.VramSlice,
    block_table_slices: [NUM_VISITS]ArenaMod.VramSlice,
    k_state_slices: [NUM_VISITS]ArenaMod.VramSlice,
    v_state_slices: [NUM_VISITS]ArenaMod.VramSlice,
    attn_state_slices: [NUM_VISITS]ArenaMod.VramSlice,
    mlp_state_slices: [NUM_VISITS]ArenaMod.VramSlice,

    // Per-visit physical block free list + sequence logical->physical mappings
    free_stacks: [NUM_VISITS][]u32,
    free_counts: [NUM_VISITS]usize,
    host_tables: [NUM_VISITS][]u32,
    ref_counts: [NUM_VISITS][]u32,
    dirty_min: [NUM_VISITS][]u32,
    dirty_max: [NUM_VISITS][]u32,
    sync_bytes_uploaded: u64 = 0,
    sync_calls: u64 = 0,

    pub fn maxLogicalBlocksForVisit(self: *const KvConvPager, visit_idx: usize) usize {
        return if (VISIT_TABLE[visit_idx].is_sliding) self.max_swa_blocks_per_seq else self.max_full_blocks_per_seq;
    }

    /// Exact device arena bytes needed by `KvConvPager.initWithHeads` for the given configuration (with 64-byte alignment slack).
    pub fn requiredArenaBytes(mode: KvCacheMode, num_seqs: usize, blocks_per_visit: usize, max_seq_len: usize) usize {
        return requiredArenaBytesWithHeads(mode, num_seqs, blocks_per_visit, max_seq_len, cfg.num_key_value_heads);
    }

    pub fn requiredArenaBytesWithHeads(
        mode: KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
    ) usize {
        const blk_bytes = bytesPerBlock(mode, num_kv_heads, cfg.head_dim, BLOCK_SIZE);
        const max_swa = (cfg.sliding_window_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const max_full = (max_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const kv_ch = num_kv_heads * cfg.head_dim;
        const conv_bytes_per_visit =
            num_seqs * 2 * (3 * kv_ch * @sizeOf(f32)) +
            num_seqs * 2 * (3 * cfg.hidden_size * @sizeOf(f32));
        var total: usize = 0;
        for (0..NUM_VISITS) |v| {
            const max_l = if (VISIT_TABLE[v].is_sliding) max_swa else max_full;
            const n_phys = if (VISIT_TABLE[v].is_sliding) @min(blocks_per_visit, num_seqs * max_swa) else blocks_per_visit;
            total += n_phys * blk_bytes + 256;
            total += num_seqs * max_l * @sizeOf(u32) + 128;
            total += conv_bytes_per_visit + 512;
        }
        return total;
    }

    pub fn blockTableVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        const max_l = self.maxLogicalBlocksForVisit(visit_idx);
        return self.block_table_slices[visit_idx].va + @as(u64, seq_idx * max_l * @sizeOf(u32));
    }

    pub fn kStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        const kv_ch = self.num_kv_heads * self.head_dim;
        return self.k_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * kv_ch * @sizeOf(f32));
    }

    pub fn vStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        const kv_ch = self.num_kv_heads * self.head_dim;
        return self.v_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * kv_ch * @sizeOf(f32));
    }

    pub fn attnStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        return self.attn_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * cfg.hidden_size * @sizeOf(f32));
    }

    pub fn mlpStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        return self.mlp_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * cfg.hidden_size * @sizeOf(f32));
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
    ) !KvConvPager {
        return initWithHeads(allocator, device, arena, mode, num_seqs, blocks_per_visit, max_seq_len, cfg.num_key_value_heads);
    }

    pub fn initWithHeads(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
    ) !KvConvPager {
        const blk_bytes = bytesPerBlock(mode, num_kv_heads, cfg.head_dim, BLOCK_SIZE);
        const max_swa = (cfg.sliding_window_size + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const max_full = (max_seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const kv_ch = num_kv_heads * cfg.head_dim;

        var self = KvConvPager{
            .allocator = allocator,
            .mode = mode,
            .num_kv_heads = num_kv_heads,
            .head_dim = cfg.head_dim,
            .block_size = BLOCK_SIZE,
            .block_bytes = blk_bytes,
            .max_seq_len = max_seq_len,
            .max_full_blocks_per_seq = max_full,
            .max_swa_blocks_per_seq = max_swa,
            .blocks_per_visit = blocks_per_visit,
            .num_seqs = num_seqs,
            .kv_pool_slices = undefined,
            .block_table_slices = undefined,
            .k_state_slices = undefined,
            .v_state_slices = undefined,
            .attn_state_slices = undefined,
            .mlp_state_slices = undefined,
            .free_stacks = undefined,
            .free_counts = undefined,
            .host_tables = undefined,
            .ref_counts = undefined,
            .dirty_min = undefined,
            .dirty_max = undefined,
        };

        var inited_visits: usize = 0;
        errdefer {
            for (0..inited_visits) |v| {
                allocator.free(self.free_stacks[v]);
                allocator.free(self.host_tables[v]);
                allocator.free(self.ref_counts[v]);
                allocator.free(self.dirty_min[v]);
                allocator.free(self.dirty_max[v]);
            }
        }

        for (0..NUM_VISITS) |v| {
            const max_l = if (VISIT_TABLE[v].is_sliding) max_swa else max_full;
            const n_phys = if (VISIT_TABLE[v].is_sliding) @min(blocks_per_visit, num_seqs * max_swa) else blocks_per_visit;
            self.free_counts[v] = n_phys;
            self.free_stacks[v] = try allocator.alloc(u32, n_phys);
            errdefer allocator.free(self.free_stacks[v]);
            for (0..n_phys) |b| {
                // Pop from tail so physical block 0 is allocated first.
                self.free_stacks[v][b] = @intCast(n_phys - 1 - b);
            }
            self.host_tables[v] = try allocator.alloc(u32, num_seqs * max_l);
            errdefer allocator.free(self.host_tables[v]);
            @memset(self.host_tables[v], TAP_NONE);
            self.ref_counts[v] = try allocator.alloc(u32, n_phys);
            errdefer allocator.free(self.ref_counts[v]);
            @memset(self.ref_counts[v], 0);
            self.dirty_min[v] = try allocator.alloc(u32, num_seqs);
            errdefer allocator.free(self.dirty_min[v]);
            @memset(self.dirty_min[v], @intCast(max_l));
            self.dirty_max[v] = try allocator.alloc(u32, num_seqs);
            errdefer allocator.free(self.dirty_max[v]);
            @memset(self.dirty_max[v], 0);

            if (arena) |ar| {
                self.kv_pool_slices[v] = try ar.alloc(n_phys * blk_bytes, 128);
                self.block_table_slices[v] = try ar.alloc(num_seqs * max_l * @sizeOf(u32), 64);
                self.k_state_slices[v] = try ar.alloc(num_seqs * 3 * kv_ch * @sizeOf(f32), 64);
                self.v_state_slices[v] = try ar.alloc(num_seqs * 3 * kv_ch * @sizeOf(f32), 64);
                self.attn_state_slices[v] = try ar.alloc(num_seqs * 3 * cfg.hidden_size * @sizeOf(f32), 64);
                self.mlp_state_slices[v] = try ar.alloc(num_seqs * 3 * cfg.hidden_size * @sizeOf(f32), 64);

                if (device) |dev| {
                    try ar.copyIn(dev, self.block_table_slices[v], std.mem.sliceAsBytes(self.host_tables[v]));
                    try ar.zeroSlice(allocator, dev, self.k_state_slices[v]);
                    try ar.zeroSlice(allocator, dev, self.v_state_slices[v]);
                    try ar.zeroSlice(allocator, dev, self.attn_state_slices[v]);
                    try ar.zeroSlice(allocator, dev, self.mlp_state_slices[v]);
                }
            } else {
                const dummy = ArenaMod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
                self.kv_pool_slices[v] = dummy;
                self.block_table_slices[v] = dummy;
                self.k_state_slices[v] = dummy;
                self.v_state_slices[v] = dummy;
                self.attn_state_slices[v] = dummy;
                self.mlp_state_slices[v] = dummy;
            }
            inited_visits = v + 1;
        }
        return self;
    }

    pub fn deinit(self: *KvConvPager) void {
        for (0..NUM_VISITS) |v| {
            self.allocator.free(self.free_stacks[v]);
            self.allocator.free(self.host_tables[v]);
            self.allocator.free(self.ref_counts[v]);
            self.allocator.free(self.dirty_min[v]);
            self.allocator.free(self.dirty_max[v]);
        }
    }

    pub fn markDirty(self: *KvConvPager, visit_idx: usize, seq_idx: usize, lb: usize) void {
        const lb32: u32 = @intCast(lb);
        if (lb32 < self.dirty_min[visit_idx][seq_idx]) self.dirty_min[visit_idx][seq_idx] = lb32;
        if (lb32 + 1 > self.dirty_max[visit_idx][seq_idx]) self.dirty_max[visit_idx][seq_idx] = lb32 + 1;
    }

    pub fn freeBlocksRemaining(self: *const KvConvPager, visit_idx: usize) usize {
        return self.free_counts[visit_idx];
    }

    pub fn logicalBlockIndex(visit_idx: usize, seq_pos: usize) usize {
        const win = VISIT_TABLE[visit_idx].window;
        const eff_pos = if (win > 0) (seq_pos & (@as(usize, win) - 1)) else seq_pos;
        return eff_pos / BLOCK_SIZE;
    }

    pub fn ensureSlot(self: *KvConvPager, seq_idx: usize, visit_idx: usize, seq_pos: usize) !u32 {
        std.debug.assert(seq_idx < self.num_seqs);
        const max_l = self.maxLogicalBlocksForVisit(visit_idx);
        const lb = logicalBlockIndex(visit_idx, seq_pos);
        if (lb >= max_l) return error.OutOfMemory;
        const tbl_idx = seq_idx * max_l + lb;
        if (self.host_tables[visit_idx][tbl_idx] == TAP_NONE) {
            const fc = self.free_counts[visit_idx];
            if (fc == 0) return error.OutOfMemory;
            const phys = self.free_stacks[visit_idx][fc - 1];
            self.free_counts[visit_idx] = fc - 1;
            self.host_tables[visit_idx][tbl_idx] = phys;
            self.ref_counts[visit_idx][phys] = 1;
            self.markDirty(visit_idx, seq_idx, lb);
        }
        return self.host_tables[visit_idx][tbl_idx];
    }

    /// Share [0..prefix_tokens) full-attention KV blocks from `src_seq` to `dst_seq`
    /// with reference counting so freeing individual sequences retains shared prefix blocks.
    pub fn sharePrefixBlocks(self: *KvConvPager, src_seq: usize, dst_seq: usize, prefix_tokens: usize) !void {
        if (src_seq >= self.num_seqs or dst_seq >= self.num_seqs or src_seq == dst_seq) return error.InvalidArgs;
        const n_blks: usize = prefix_tokens / BLOCK_SIZE;
        if (n_blks == 0) return;
        for (0..NUM_VISITS) |v| {
            if (VISIT_TABLE[v].is_sliding) continue;
            const max_l = self.maxLogicalBlocksForVisit(v);
            if (n_blks > max_l) return error.OutOfMemory;
            const src_row = self.host_tables[v][src_seq * max_l ..][0..max_l];
            const dst_row = self.host_tables[v][dst_seq * max_l ..][0..max_l];
            for (0..n_blks) |lb| {
                const phys = src_row[lb];
                if (phys == TAP_NONE) return error.InvalidArgs;
                const cur = dst_row[lb];
                if (cur == phys) continue;
                if (cur != TAP_NONE) {
                    if (self.ref_counts[v][cur] > 0) self.ref_counts[v][cur] -= 1;
                    if (self.ref_counts[v][cur] == 0) {
                        const fc = self.free_counts[v];
                        self.free_stacks[v][fc] = cur;
                        self.free_counts[v] = fc + 1;
                    }
                }
                dst_row[lb] = phys;
                self.ref_counts[v][phys] += 1;
                self.markDirty(v, dst_seq, lb);
            }
        }
    }

    pub fn ensureRangeAllVisits(self: *KvConvPager, seq_idx: usize, start_pos: usize, count: usize) !void {
        for (0..NUM_VISITS) |v| {
            for (0..count) |i| {
                _ = try self.ensureSlot(seq_idx, v, start_pos + i);
            }
        }
    }

    pub fn syncTablesToDevice(self: *KvConvPager, device: hal.DeviceHAL, arena: *const ArenaMod.VramArena) hal.Error!void {
        for (0..NUM_VISITS) |v| {
            const max_l = self.maxLogicalBlocksForVisit(v);
            const base = self.block_table_slices[v];
            for (0..self.num_seqs) |s| {
                const lo: usize = self.dirty_min[v][s];
                const hi: usize = self.dirty_max[v][s];
                if (lo < hi) {
                    const byte_off = (s * max_l + lo) * @sizeOf(u32);
                    const byte_len = (hi - lo) * @sizeOf(u32);
                    try arena.copyIn(
                        device,
                        .{ .va = base.va + byte_off, .offset = base.offset + byte_off, .size = byte_len },
                        std.mem.sliceAsBytes(self.host_tables[v][s * max_l + lo .. s * max_l + hi]),
                    );
                    self.sync_bytes_uploaded += byte_len;
                    self.sync_calls += 1;
                    self.dirty_min[v][s] = @intCast(max_l);
                    self.dirty_max[v][s] = 0;
                }
            }
        }
    }

    pub fn freeSequence(self: *KvConvPager, seq_idx: usize) void {
        std.debug.assert(seq_idx < self.num_seqs);
        for (0..NUM_VISITS) |v| {
            const max_l = self.maxLogicalBlocksForVisit(v);
            const row = self.host_tables[v][seq_idx * max_l ..][0..max_l];
            for (row, 0..) |*entry, lb| {
                if (entry.* != TAP_NONE) {
                    const phys = entry.*;
                    if (self.ref_counts[v][phys] > 0) {
                        self.ref_counts[v][phys] -= 1;
                    }
                    if (self.ref_counts[v][phys] == 0) {
                        const fc = self.free_counts[v];
                        self.free_stacks[v][fc] = phys;
                        self.free_counts[v] = fc + 1;
                    }
                    entry.* = TAP_NONE;
                    self.markDirty(v, seq_idx, lb);
                }
            }
        }
    }

    /// Free any full-attention logical blocks at index `>= (new_len + BLOCK_SIZE - 1) / BLOCK_SIZE`
    /// for `seq_idx`, respecting reference counts. SWA ring blocks stay allocated unless sequence is freed.
    pub fn truncateSequence(self: *KvConvPager, seq_idx: usize, new_len: usize) void {
        std.debug.assert(seq_idx < self.num_seqs);
        const keep_blks: usize = (new_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for (0..NUM_VISITS) |v| {
            if (VISIT_TABLE[v].is_sliding) continue;
            const max_l = self.maxLogicalBlocksForVisit(v);
            if (keep_blks >= max_l) continue;
            const row = self.host_tables[v][seq_idx * max_l ..][0..max_l];
            for (row[keep_blks..], keep_blks..) |*entry, lb| {
                if (entry.* != TAP_NONE) {
                    const phys = entry.*;
                    if (self.ref_counts[v][phys] > 0) {
                        self.ref_counts[v][phys] -= 1;
                    }
                    if (self.ref_counts[v][phys] == 0) {
                        const fc = self.free_counts[v];
                        self.free_stacks[v][fc] = phys;
                        self.free_counts[v] = fc + 1;
                    }
                    entry.* = TAP_NONE;
                    self.markDirty(v, seq_idx, lb);
                }
            }
        }
    }

    pub fn resetConvStates(self: *const KvConvPager, allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *const ArenaMod.VramArena) !void {
        for (0..NUM_VISITS) |v| {
            try arena.zeroSlice(allocator, device, self.k_state_slices[v]);
            try arena.zeroSlice(allocator, device, self.v_state_slices[v]);
            try arena.zeroSlice(allocator, device, self.attn_state_slices[v]);
            try arena.zeroSlice(allocator, device, self.mlp_state_slices[v]);
        }
    }
};

test "48-visit schedule has 40 SWA + 8 Full visits and exact tap slots" {
    var swa_count: usize = 0;
    var full_count: usize = 0;
    var tap_visits: [4]usize = .{ 999, 999, 999, 999 };
    var n_taps: usize = 0;
    for (VISIT_TABLE, 0..) |e, i| {
        try std.testing.expectEqual(@as(u8, @intCast(i)), e.visit_idx);
        if (e.is_sliding) swa_count += 1 else full_count += 1;
        if (e.tap_slot != TAP_NONE) {
            try std.testing.expect(n_taps < 3);
            tap_visits[e.tap_slot] = i;
            n_taps += 1;
        }
        if (i >= 18 and i < 42) {
            try std.testing.expect(e.has_msgs);
            try std.testing.expect(e.is_loop);
        } else {
            try std.testing.expect(!e.has_msgs);
        }
    }
    try std.testing.expectEqual(@as(usize, 40), swa_count);
    try std.testing.expectEqual(@as(usize, 8), full_count);
    try std.testing.expectEqual(@as(usize, 3), n_taps);
    try std.testing.expectEqual(@as(usize, 5), tap_visits[0]);
    try std.testing.expectEqual(@as(usize, 23), tap_visits[1]);
    try std.testing.expectEqual(@as(usize, 41), tap_visits[2]);
}

test "KvConvPager INT8 144 B/head sizing, SWA ring wrap, and Full block reuse" {
    try std.testing.expectEqual(@as(usize, 144), headRecordBytes(.int8_per32, 128));
    try std.testing.expectEqual(@as(usize, 256), headRecordBytes(.fp16, 128));
    try std.testing.expectEqual(@as(usize, 36864), bytesPerBlock(.int8_per32, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 65536), bytesPerBlock(.fp16, 8, 128, 16));

    var pager = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 2, 160, 2560);
    defer pager.deinit();

    // SWA visit 0 wraps modulo W=1024 -> stays capped at 64 blocks over pos=0..2500
    for (0..2500) |p| {
        const blk0 = try pager.ensureSlot(0, 0, p);
        try std.testing.expect(blk0 < 64);
    }
    try std.testing.expectEqual(@as(usize, 128 - 64), pager.freeBlocksRemaining(0));
    // Verify wrap-around addresses match pos % 1024
    try std.testing.expectEqual(try pager.ensureSlot(0, 0, 12), try pager.ensureSlot(0, 0, 1024 + 12));

    // Full visit 5 allocates linearly without wrapping (157 blocks for 2500 tokens)
    for (0..2500) |p| {
        _ = try pager.ensureSlot(0, 5, p);
    }
    try std.testing.expectEqual(@as(usize, 160 - 157), pager.freeBlocksRemaining(5));

    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 128), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 160), pager.freeBlocksRemaining(5));

    // Verify truncateSequence reclaims full-attention blocks beyond new_len.
    try pager.ensureRangeAllVisits(0, 0, 48); // 3 full blocks
    try std.testing.expectEqual(@as(usize, 160 - 3), pager.freeBlocksRemaining(5));
    pager.truncateSequence(0, 20); // keeps 2 blocks (0..31), frees block 2
    try std.testing.expectEqual(@as(usize, 160 - 2), pager.freeBlocksRemaining(5));
}

test "KvConvPager 128K (131072) and 1M (1048576) long-context scaling invariants" {
    // 128K = 131,072 tokens -> 8,192 blocks of 16 tokens on the 8 full-attention visits;
    // the 40 SWA visits stay capped at 64 blocks (W=1024).
    const ctx_128k: usize = 131_072;
    const blks_128k: usize = ctx_128k / BLOCK_SIZE; // 8,192
    var p128 = try KvConvPager.init(std.testing.allocator, null, null, .fp16, 1, blks_128k, ctx_128k);
    defer p128.deinit();

    try std.testing.expectEqual(@as(usize, 8192), p128.maxLogicalBlocksForVisit(5));
    try std.testing.expectEqual(@as(usize, 64), p128.maxLogicalBlocksForVisit(0));
    try std.testing.expectEqual(@as(usize, 64), p128.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 8192), p128.freeBlocksRemaining(5));

    // Map edge + midpoint tokens at 128K (start, depth 0.5, tail)
    try std.testing.expectEqual(@as(u32, 0), try p128.ensureSlot(0, 5, 17));
    try std.testing.expectEqual(@as(u32, 1), try p128.ensureSlot(0, 5, 65_536));
    try std.testing.expectEqual(@as(u32, 2), try p128.ensureSlot(0, 5, 131_071));
    try std.testing.expectEqual(@as(usize, 4096), KvConvPager.logicalBlockIndex(5, 65_536));
    try std.testing.expectEqual(@as(usize, 8191), KvConvPager.logicalBlockIndex(5, 131_071));
    try std.testing.expectEqual(@as(usize, 0), KvConvPager.logicalBlockIndex(0, 131_071 - 1024 + 16));
    try std.testing.expectEqual(@as(usize, 1), KvConvPager.logicalBlockIndex(0, 131_072 - 1024 + 16));

    // Verify 1M = 1,048,576 tokens metadata & block capacity budget (TP=2/4 target)
    const ctx_1m: usize = 1_048_576;
    const blks_1m: usize = ctx_1m / BLOCK_SIZE; // 65,536
    var p1m = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 1, blks_1m, ctx_1m);
    defer p1m.deinit();

    try std.testing.expectEqual(@as(usize, 65_536), p1m.maxLogicalBlocksForVisit(5));
    try std.testing.expectEqual(@as(usize, 64), p1m.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 65_536), p1m.freeBlocksRemaining(5));
    try std.testing.expectEqual(@as(u32, 0), try p1m.ensureSlot(0, 5, 1_048_575));
}

test "kv_conv_pager shared prefix refcounts" {
    const prefix_len: usize = 131_072; // 128K -> 8192 blocks
    const tail_tokens: usize = 32; // +2 private blocks per seq
    const blocks_per_visit: usize = 8192 + 4 * 4;
    var pager = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 4, blocks_per_visit, prefix_len + tail_tokens);
    defer pager.deinit();

    // Seq 0 allocates the 128K prefix across all full-attention visits, then shares it with seqs 1..3.
    var pos: usize = 0;
    while (pos < prefix_len) : (pos += BLOCK_SIZE) {
        for (0..NUM_VISITS) |v| {
            if (!VISIT_TABLE[v].is_sliding) {
                _ = try pager.ensureSlot(0, v, pos);
            }
        }
    }
    try pager.sharePrefixBlocks(0, 1, prefix_len);
    try pager.sharePrefixBlocks(0, 2, prefix_len);
    try pager.sharePrefixBlocks(0, 3, prefix_len);

    // Each sequence allocates a private tail past the shared prefix.
    for (0..4) |s| {
        for (0..tail_tokens) |t| {
            _ = try pager.ensureSlot(s, 5, prefix_len + t);
        }
    }
    // 8192 shared + 4 * 2 private = 8200 blocks used.
    try std.testing.expectEqual(@as(usize, blocks_per_visit - 8200), pager.freeBlocksRemaining(5));

    // Freeing seqs 1..3 returns their 2*3=6 private blocks while keeping all 8192 shared blocks intact.
    pager.freeSequence(1);
    pager.freeSequence(2);
    pager.freeSequence(3);
    try std.testing.expectEqual(@as(usize, blocks_per_visit - 8194), pager.freeBlocksRemaining(5));

    // Freeing seq 0 drops shared refcounts to 0 and restores the full pool.
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, blocks_per_visit), pager.freeBlocksRemaining(5));
}

test "KvConvPager dirty-slot tracking records exact mutated logical block spans" {
    var pager = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 3, 64, 512);
    defer pager.deinit();

    // Clean at init
    try std.testing.expectEqual(@as(u32, 32), pager.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 0), pager.dirty_max[5][0]);

    // Allocate blocks 1 and 2 on seq 0 (pos 16 and 32)
    _ = try pager.ensureSlot(0, 5, 16);
    _ = try pager.ensureSlot(0, 5, 32);
    try std.testing.expectEqual(@as(u32, 1), pager.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 3), pager.dirty_max[5][0]);
    try std.testing.expectEqual(@as(u32, 32), pager.dirty_min[5][1]);
    try std.testing.expectEqual(@as(u32, 0), pager.dirty_max[5][1]);

    // Share 1 block (needs block 0 on all full-attention visits first) -> marks seq 1 lb=0
    try pager.ensureRangeAllVisits(0, 0, BLOCK_SIZE);
    try pager.sharePrefixBlocks(0, 1, BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 0), pager.dirty_min[5][1]);
    try std.testing.expectEqual(@as(u32, 1), pager.dirty_max[5][1]);

    // Reset dirty markers manually, then verify truncateSequence marks only truncated span [1..3)
    pager.dirty_min[5][0] = 32;
    pager.dirty_max[5][0] = 0;
    pager.truncateSequence(0, BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 1), pager.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 3), pager.dirty_max[5][0]);

    // freeSequence on seq 0 clears lb=0 and marks [0..1) when reset
    pager.dirty_min[5][0] = 32;
    pager.dirty_max[5][0] = 0;
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(u32, 0), pager.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 1), pager.dirty_max[5][0]);
}
