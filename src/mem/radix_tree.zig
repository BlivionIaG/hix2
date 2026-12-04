const std = @import("std");
const KvPagerMod = @import("kv_pager.zig");
const PagerMod = @import("kv_conv_pager.zig");

pub const BLOCK_SIZE: usize = KvPagerMod.BLOCK_SIZE; // 16 tokens
pub const MAX_TRACKED_LAYERS: usize = 64;
pub const NUM_FULL_VISITS: usize = 8;
pub const INKLING2_FULL_VISIT_INDICES = [NUM_FULL_VISITS]usize{ 5, 11, 17, 23, 29, 35, 41, 47 };
pub const FULL_VISIT_INDICES = INKLING2_FULL_VISIT_INDICES;

comptime {
    for (INKLING2_FULL_VISIT_INDICES) |fv| {
        if (PagerMod.VISIT_TABLE[fv].is_sliding) {
            @compileError("INKLING2_FULL_VISIT_INDICES must reference non-sliding visits");
        }
    }
}

pub const RadixNode = struct {
    id: u32,
    parent: ?u32,
    tokens: [BLOCK_SIZE]u32,
    block_hash: u64,
    child_count: u32,
    last_used_tick: u64,
    pinned_snapshot_slot: ?u32,
    alive: bool,
};

pub const MatchResult = struct {
    matched_tokens: usize,
    matched_blocks: usize,
    last_node_id: ?u32,
    snapshot_slot: ?u32,
    snapshot_tokens: usize,
};

/// Block-granular Radix Prefix Hash Tree over runtime-configured full-attention layers of `KvPager`.
/// Guarantees zero hash-collision false hits via exact `[16]u32` block comparison.
pub const RadixTree = struct {
    allocator: std.mem.Allocator,
    tracked_buf: [MAX_TRACKED_LAYERS]usize,
    tracked_len: usize,
    nodes: std.ArrayList(RadixNode),
    phys_blocks_pool: std.ArrayList(u32),
    // Map (parent_or_max, block_hash) -> candidate node IDs (chain on rare hash collision)
    edge_head: std.AutoHashMap(u64, u32),
    edge_next: std.ArrayList(?u32),
    tick: u64,
    cached_blocks: usize,

    pub fn init(allocator: std.mem.Allocator) RadixTree {
        return initWithLayers(allocator, &INKLING2_FULL_VISIT_INDICES);
    }

    pub fn initWithLayers(allocator: std.mem.Allocator, layers: []const usize) RadixTree {
        std.debug.assert(layers.len > 0 and layers.len <= MAX_TRACKED_LAYERS);
        var buf: [MAX_TRACKED_LAYERS]usize = @splat(0);
        @memcpy(buf[0..layers.len], layers);
        return .{
            .allocator = allocator,
            .tracked_buf = buf,
            .tracked_len = layers.len,
            .nodes = std.ArrayList(RadixNode).empty,
            .phys_blocks_pool = std.ArrayList(u32).empty,
            .edge_head = std.AutoHashMap(u64, u32).init(allocator),
            .edge_next = std.ArrayList(?u32).empty,
            .tick = 1,
            .cached_blocks = 0,
        };
    }

    pub fn trackedLayers(self: *const RadixTree) []const usize {
        return self.tracked_buf[0..self.tracked_len];
    }

    fn nodePhysBlocks(self: *const RadixTree, nid: u32) []const u32 {
        const start = @as(usize, nid) * self.tracked_len;
        return self.phys_blocks_pool.items[start .. start + self.tracked_len];
    }

    pub fn deinit(self: *RadixTree) void {
        self.edge_head.deinit();
        self.edge_next.deinit(self.allocator);
        self.phys_blocks_pool.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
    }

    fn hashBlock(block_tokens: *const [BLOCK_SIZE]u32) u64 {
        var h: u64 = 0x9e37_79b9_7f4a_7c15;
        for (block_tokens) |tok| {
            h ^= @as(u64, tok) +% 0x517c_c1b7_2722_0a95;
            h *%= 0xbf58_476d_1ce4_e5b9;
            h ^= h >> 31;
        }
        return h;
    }

    fn edgeKey(parent: ?u32, blk_hash: u64) u64 {
        const p: u64 = if (parent) |pid| @as(u64, pid) + 1 else 0;
        return (p *% 0x9e37_79b9_7f4a_7c15) ^ blk_hash;
    }

    fn findChild(self: *const RadixTree, parent: ?u32, blk: *const [BLOCK_SIZE]u32, blk_hash: u64) ?u32 {
        const ek = edgeKey(parent, blk_hash);
        var cur: ?u32 = self.edge_head.get(ek);
        while (cur) |nid| {
            const node = &self.nodes.items[nid];
            if (node.alive and node.parent == parent and node.block_hash == blk_hash and std.mem.eql(u32, &node.tokens, blk)) {
                return nid;
            }
            cur = self.edge_next.items[nid];
        }
        return null;
    }

    /// Finds the longest block-aligned cached prefix of `tokens`, updating LRU ticks.
    pub fn matchPrefix(self: *RadixTree, tokens: []const u32) MatchResult {
        const n_full_blks = tokens.len / BLOCK_SIZE;
        var parent: ?u32 = null;
        var matched: usize = 0;
        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;

        self.tick += 1;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h) orelse break;
            self.nodes.items[nid].last_used_tick = self.tick;
            parent = nid;
            last_nid = nid;
            matched += 1;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = matched * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = matched * BLOCK_SIZE,
            .matched_blocks = matched,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    /// Binds matched RadixTree full-attention physical blocks into `pager` for `seq_idx`
    /// and increments ref-counts so active sequences hold a live reference.
    pub fn bindPrefixToSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
    ) !MatchResult {
        const res = self.matchPrefix(tokens);
        if (res.matched_blocks == 0) return res;

        const layers = self.trackedLayers();
        var parent: ?u32 = null;
        for (0..res.matched_blocks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h).?;
            const pblocks = self.nodePhysBlocks(nid);
            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (lb >= max_l) return error.OutOfMemory;
                const tbl_idx = seq_idx * max_l + lb;
                const cur = pager.host_tables[fv][tbl_idx];
                const phys = pblocks[fi];
                if (cur != phys) {
                    if (cur != KvPagerMod.TAP_NONE) {
                        if (pager.ref_counts[fv][cur] > 0) pager.ref_counts[fv][cur] -= 1;
                        if (pager.ref_counts[fv][cur] == 0) {
                            const fc = pager.free_counts[fv];
                            pager.free_stacks[fv][fc] = cur;
                            pager.free_counts[fv] = fc + 1;
                        }
                    }
                    pager.host_tables[fv][tbl_idx] = phys;
                    pager.ref_counts[fv][phys] += 1;
                    pager.markDirty(fv, seq_idx, lb);
                }
            }
            parent = nid;
        }
        return res;
    }

    /// Inserts all complete 16-token blocks of `tokens` held by `seq_idx` in `pager` into the
    /// RadixTree, incrementing `pager.ref_counts` once per tree-held block.
    pub fn insertFromSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
        snapshot_slot: ?u32,
    ) !?u32 {
        const n_full_blks = tokens.len / BLOCK_SIZE;
        if (n_full_blks == 0) return null;

        const layers = self.trackedLayers();
        var phys_tmp: [MAX_TRACKED_LAYERS]u32 = undefined;
        self.tick += 1;
        var parent: ?u32 = null;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            if (self.findChild(parent, blk_ptr, h)) |existing| {
                self.nodes.items[existing].last_used_tick = self.tick;
                if (lb + 1 == n_full_blks and snapshot_slot != null) {
                    self.nodes.items[existing].pinned_snapshot_slot = snapshot_slot;
                }
                parent = existing;
                continue;
            }

            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (lb >= max_l) return error.OutOfMemory;
                const phys = pager.host_tables[fv][seq_idx * max_l + lb];
                if (phys == KvPagerMod.TAP_NONE) return error.UnallocatedBlock;
                phys_tmp[fi] = phys;
            }

            const new_id: u32 = @intCast(self.nodes.items.len);
            try self.phys_blocks_pool.appendSlice(self.allocator, phys_tmp[0..self.tracked_len]);
            errdefer self.phys_blocks_pool.shrinkRetainingCapacity(@as(usize, new_id) * self.tracked_len);
            try self.nodes.append(self.allocator, .{
                .id = new_id,
                .parent = parent,
                .tokens = blk_ptr.*,
                .block_hash = h,
                .child_count = 0,
                .last_used_tick = self.tick,
                .pinned_snapshot_slot = if (lb + 1 == n_full_blks) snapshot_slot else null,
                .alive = true,
            });
            const ek = edgeKey(parent, h);
            const prev_head = self.edge_head.get(ek);
            try self.edge_next.append(self.allocator, prev_head);
            try self.edge_head.put(ek, new_id);

            if (parent) |pid| {
                self.nodes.items[pid].child_count += 1;
            }
            for (layers, 0..) |fv, fi| {
                pager.ref_counts[fv][phys_tmp[fi]] += 1;
            }
            self.cached_blocks += 1;
            parent = new_id;
        }
        return parent;
    }

    fn nodeCanEvict(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.child_count != 0) return false;
        const pblocks = self.nodePhysBlocks(nid);
        // Evictable only when the RadixTree itself is the sole remaining holder (ref_count <= 1)
        for (self.trackedLayers(), 0..) |fv, fi| {
            if (pager.ref_counts[fv][pblocks[fi]] > 1) return false;
        }
        return true;
    }

    pub fn detachSnapshotSlot(self: *RadixTree, ss: u32) void {
        for (self.nodes.items) |*node| {
            if (node.alive) {
                if (node.pinned_snapshot_slot) |ps| {
                    if (ps == ss) node.pinned_snapshot_slot = null;
                }
            }
        }
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain), collecting any released snapshot slot IDs.
    pub fn evictLruWithSnaps(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
    ) usize {
        const layers = self.trackedLayers();
        var freed: usize = 0;
        while (freed < target_blocks) {
            var best_id: ?u32 = null;
            var best_tick: u64 = std.math.maxInt(u64);
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (self.nodeCanEvict(pager, nid) and n.last_used_tick < best_tick) {
                    best_tick = n.last_used_tick;
                    best_id = nid;
                }
            }
            const ev_id = best_id orelse break;
            const node = &self.nodes.items[ev_id];
            if (node.pinned_snapshot_slot) |ss| {
                if (freed_snaps) |fs| {
                    if (snap_alloc) |sa| {
                        fs.append(sa, ss) catch {};
                    }
                }
                node.pinned_snapshot_slot = null;
            }
            node.alive = false;
            if (node.parent) |pid| {
                if (self.nodes.items[pid].child_count > 0) {
                    self.nodes.items[pid].child_count -= 1;
                }
            }
            const pblocks = self.nodePhysBlocks(ev_id);
            for (layers, 0..) |fv, fi| {
                const pb = pblocks[fi];
                if (pager.ref_counts[fv][pb] > 0) pager.ref_counts[fv][pb] -= 1;
                if (pager.ref_counts[fv][pb] == 0) {
                    const fc = pager.free_counts[fv];
                    pager.free_stacks[fv][fc] = pb;
                    pager.free_counts[fv] = fc + 1;
                }
            }
            if (self.cached_blocks > 0) self.cached_blocks -= 1;
            freed += 1;
        }
        return freed;
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain). Returns number of cached blocks freed.
    pub fn evictLru(self: *RadixTree, pager: *KvPagerMod.KvPager, target_blocks: usize) usize {
        return self.evictLruWithSnaps(pager, target_blocks, null, null);
    }

    pub fn clearAll(self: *RadixTree, pager: *KvPagerMod.KvPager) usize {
        return self.evictLru(pager, std.math.maxInt(usize));
    }
};

test "RadixTree prefix match, branching, collision-free verification, and zero-leak eviction" {
    const allocator = std.testing.allocator;
    var pager = try PagerMod.KvConvPager.init(allocator, null, null, .int8_per32, 3, 64, 512);
    defer pager.deinit();

    var tree = RadixTree.init(allocator);
    defer tree.deinit();

    var prompt_a: [48]u32 = undefined;
    var prompt_b: [48]u32 = undefined;
    for (0..48) |i| {
        prompt_a[i] = @intCast(100 + i);
        prompt_b[i] = if (i < 32) prompt_a[i] else @intCast(500 + i);
    }

    const start_free = pager.freeBlocksRemaining(5);
    try pager.ensureRangeAllVisits(0, 0, 48);
    _ = try tree.insertFromSeq(pager.kvPager(), 0, &prompt_a, 0);
    pager.freeSequence(0);

    // Three cached blocks pinned by RadixTree
    try std.testing.expectEqual(@as(usize, 3), tree.cached_blocks);
    try std.testing.expectEqual(start_free - 3, pager.freeBlocksRemaining(5));

    // Match partial prefix of prompt_b (32 tokens = 2 blocks) -> bind to seq 1
    const mr = try tree.bindPrefixToSeq(pager.kvPager(), 1, &prompt_b);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    try std.testing.expectEqual(@as(usize, 2), mr.matched_blocks);

    // Pinned blocks (0, 1) cannot be evicted while seq 1 holds ref_count=2; leaf block 2 CAN evict!
    const freed1 = tree.evictLru(pager.kvPager(), 3);
    try std.testing.expectEqual(@as(usize, 1), freed1);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);

    // Release seq 1, then clearAll() returns all physical blocks cleanly with zero leaks!
    pager.freeSequence(1);
    const freed2 = tree.clearAll(pager.kvPager());
    try std.testing.expectEqual(@as(usize, 2), freed2);
    try std.testing.expectEqual(start_free, pager.freeBlocksRemaining(5));
}

test "RadixTree evictLruWithSnaps collects released snapshot slots and detachSnapshotSlot clears without evicting KV" {
    const allocator = std.testing.allocator;
    var pager = try PagerMod.KvConvPager.init(allocator, null, null, .int8_per32, 2, 64, 512);
    defer pager.deinit();

    var tree = RadixTree.init(allocator);
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(1000 + i);
    try pager.ensureRangeAllVisits(0, 0, 32);
    _ = try tree.insertFromSeq(pager.kvPager(), 0, &prompt, 3);
    pager.freeSequence(0);

    // Detach slot 3 keeps KV blocks pinned (2 blocks remain)
    tree.detachSnapshotSlot(3);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);
    try std.testing.expectEqual(@as(?u32, null), tree.matchPrefix(&prompt).snapshot_slot);

    // Re-pin slot 5 on leaf node and test evictLruWithSnaps collection
    _ = try tree.insertFromSeq(pager.kvPager(), 0, &.{}, null); // no-op safety check
    const leaf_id = tree.matchPrefix(&prompt).last_node_id.?;
    tree.nodes.items[leaf_id].pinned_snapshot_slot = 5;

    var released = std.ArrayList(u32).empty;
    defer released.deinit(allocator);
    const ev = tree.evictLruWithSnaps(pager.kvPager(), 1, &released, allocator);
    try std.testing.expectEqual(@as(usize, 1), ev);
    try std.testing.expectEqualSlices(u32, &.{5}, released.items);
    _ = tree.clearAll(pager.kvPager());
}

test "RadixTree initWithLayers tracks Qwen4 10-layer KvPager" {
    const allocator = std.testing.allocator;
    const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    const layers = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var tree = RadixTree.initWithLayers(allocator, &layers);
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(700 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt, null);
    pager.freeSequence(0);

    const mr = try tree.bindPrefixToSeq(&pager, 1, &prompt);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 2), tree.clearAll(&pager));
    try std.testing.expectEqual(@as(usize, 64), pager.freeBlocksRemaining(9));
}
