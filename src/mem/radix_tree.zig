const std = @import("std");
const hal = @import("../hal/hal.zig");
const vpage = @import("vpage.zig");
const KvPagerMod = @import("kv_pager.zig");
const KvOffloadMod = @import("kv_offload.zig");

pub const BLOCK_SIZE: usize = KvPagerMod.BLOCK_SIZE; // 16 tokens
pub const MAX_TRACKED_LAYERS: usize = 64;

pub const RadixNode = struct {
    id: u32,
    parent: ?u32,
    tokens: [BLOCK_SIZE]u32,
    block_hash: u64,
    child_count: u32,
    last_used_tick: u64,
    pinned_snapshot_slot: ?u32,
    tier: vpage.Tier = .vram,
    offload_slot: u32 = vpage.NONE,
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
    offloaded_ram_blocks: usize = 0,
    offloaded_disk_blocks: usize = 0,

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

    fn nodePhysBlocksMut(self: *RadixTree, nid: u32) []u32 {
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

    fn releasePagerSlot(pager: *KvPagerMod.KvPager, fv: usize, pb: u32) void {
        if (pb == KvPagerMod.TAP_NONE) return;
        if (pager.ref_counts[fv][pb] > 0) pager.ref_counts[fv][pb] -= 1;
        if (pager.ref_counts[fv][pb] == 0) {
            const fc = pager.free_counts[fv];
            pager.free_stacks[fv][fc] = pb;
            pager.free_counts[fv] = fc + 1;
        }
    }

    fn bindVramNodeToSeq(
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        seq_idx: usize,
        lb: usize,
        pblocks: []const u32,
    ) !void {
        for (layers, 0..) |fv, fi| {
            const max_l = pager.maxLogicalBlocksForLayer(fv);
            if (lb >= max_l) return error.OutOfMemory;
            const tbl_idx = seq_idx * max_l + lb;
            const cur = pager.host_tables[fv][tbl_idx];
            const phys = pblocks[fi];
            std.debug.assert(phys != KvPagerMod.TAP_NONE);
            if (cur != phys) {
                releasePagerSlot(pager, fv, cur);
                pager.host_tables[fv][tbl_idx] = phys;
                pager.ref_counts[fv][phys] += 1;
                pager.markDirty(fv, seq_idx, lb);
            }
        }
    }

    fn unbindSeqBlock(pager: *KvPagerMod.KvPager, layers: []const usize, seq_idx: usize, lb: usize) void {
        for (layers) |fv| {
            const max_l = pager.maxLogicalBlocksForLayer(fv);
            if (lb >= max_l) continue;
            const tbl_idx = seq_idx * max_l + lb;
            const cur = pager.host_tables[fv][tbl_idx];
            if (cur != KvPagerMod.TAP_NONE) {
                releasePagerSlot(pager, fv, cur);
                pager.host_tables[fv][tbl_idx] = KvPagerMod.TAP_NONE;
                pager.markDirty(fv, seq_idx, lb);
            }
        }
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

    /// Binds matched VRAM RadixTree physical blocks into `pager` for `seq_idx`,
    /// stopping before any offloaded (.ram/.disk) node when called without an offload store.
    pub fn bindPrefixToSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
    ) !MatchResult {
        const layers = self.trackedLayers();
        const n_full_blks = tokens.len / BLOCK_SIZE;
        self.tick += 1;
        var parent: ?u32 = null;
        var bound: usize = 0;
        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;

        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h) orelse break;
            if (self.nodes.items[nid].tier != .vram) break;
            self.nodes.items[nid].last_used_tick = self.tick;
            try bindVramNodeToSeq(pager, layers, seq_idx, lb, self.nodePhysBlocks(nid));
            parent = nid;
            last_nid = nid;
            bound += 1;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = bound * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = bound * BLOCK_SIZE,
            .matched_blocks = bound,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    /// Binds matched RadixTree blocks into `pager` for `seq_idx`, promoting any `.ram`/`.disk`
    /// blocks back into VRAM via `store_opt` (with zero-CPU-wait hardware barrier on `q_compute`).
    pub fn bindPrefixWithOffload(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        tokens: []const u32,
        max_blocks_opt: ?usize,
    ) !MatchResult {
        const store = store_opt orelse return self.bindPrefixToSeq(pager, seq_idx, tokens);
        const raw_limit = tokens.len / BLOCK_SIZE;
        const limit = if (max_blocks_opt) |mb| @min(raw_limit, mb) else raw_limit;
        if (limit == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        var matched_nids = std.ArrayList(u32).empty;
        defer matched_nids.deinit(self.allocator);
        self.tick += 1;
        var parent: ?u32 = null;
        for (0..limit) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h) orelse break;
            self.nodes.items[nid].last_used_tick = self.tick;
            try matched_nids.append(self.allocator, nid);
            parent = nid;
        }
        if (matched_nids.items.len == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        const layers = self.trackedLayers();
        // Pass 1: Bind all already-resident VRAM nodes first so ref_counts protect them from eviction/demotion.
        for (matched_nids.items, 0..) |nid, lb| {
            if (self.nodes.items[nid].tier == .vram) {
                try bindVramNodeToSeq(pager, layers, seq_idx, lb, self.nodePhysBlocks(nid));
            }
        }

        // Pass 2: Stage .disk -> .ram and async H2D .ram -> .vram for non-resident nodes.
        var promoted_ram_slots = std.ArrayList(u32).empty;
        defer promoted_ram_slots.deinit(self.allocator);
        var bound_count: usize = matched_nids.items.len;

        for (matched_nids.items, 0..) |nid, lb| {
            if (self.nodes.items[nid].tier == .vram) continue;

            // Ensure at least 1 free physical VRAM block on every tracked layer.
            var need_vram = false;
            for (layers) |fv| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (lb >= max_l) return error.OutOfMemory;
                if (pager.host_tables[fv][seq_idx * max_l + lb] == KvPagerMod.TAP_NONE and pager.freeBlocksRemaining(fv) == 0) {
                    need_vram = true;
                }
            }
            if (need_vram) {
                if (store.freeRamSlots() == 0 and promoted_ram_slots.items.len > 0) {
                    try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);
                    promoted_ram_slots.clearRetainingCapacity();
                    try store.drainAll();
                }
                _ = try self.demoteLruToOffload(pager, store, 1);
                var still_short = false;
                for (layers) |fv| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (pager.host_tables[fv][seq_idx * max_l + lb] == KvPagerMod.TAP_NONE and pager.freeBlocksRemaining(fv) == 0) {
                        still_short = true;
                        break;
                    }
                }
                if (still_short) {
                    _ = self.evictLruWithSnapsEx(pager, store, 1, null, null, false);
                }
                for (layers) |fv| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (pager.host_tables[fv][seq_idx * max_l + lb] == KvPagerMod.TAP_NONE and pager.freeBlocksRemaining(fv) == 0) {
                        bound_count = lb;
                        break;
                    }
                }
                if (bound_count == lb) {
                    for (lb..matched_nids.items.len) |rb| {
                        unbindSeqBlock(pager, layers, seq_idx, rb);
                    }
                    break;
                }
            }

            if (self.nodes.items[nid].tier == .disk) {
                if (store.freeRamSlots() == 0 and promoted_ram_slots.items.len > 0) {
                    try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);
                    promoted_ram_slots.clearRetainingCapacity();
                    try store.drainAll();
                }
                if (store.freeRamSlots() == 0) {
                    store.pollCompletions();
                    if (store.freeRamSlots() == 0 and store.pending_batches.items.len > 0) {
                        try store.drainAll();
                    }
                    if (store.freeRamSlots() == 0) {
                        if (!try self.spillColdestRamNodeToDisk(store, matched_nids.items[lb..])) {
                            bound_count = lb;
                            for (lb..matched_nids.items.len) |rb| {
                                unbindSeqBlock(pager, layers, seq_idx, rb);
                            }
                            break;
                        }
                    }
                }
                const dslot = self.nodes.items[nid].offload_slot;
                const rslot = try store.stageDiskToRam(dslot);
                self.nodes.items[nid].tier = .ram;
                self.nodes.items[nid].offload_slot = rslot;
                if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                self.offloaded_ram_blocks += 1;
            }

            const pblocks = self.nodePhysBlocksMut(nid);
            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                const tbl_idx = seq_idx * max_l + lb;
                const cur = pager.host_tables[fv][tbl_idx];
                if (cur != KvPagerMod.TAP_NONE) {
                    releasePagerSlot(pager, fv, cur);
                    pager.host_tables[fv][tbl_idx] = KvPagerMod.TAP_NONE;
                }
                const fc = pager.free_counts[fv];
                std.debug.assert(fc > 0);
                const pb = pager.free_stacks[fv][fc - 1];
                pager.free_counts[fv] = fc - 1;
                pblocks[fi] = pb;
                pager.host_tables[fv][tbl_idx] = pb;
                pager.ref_counts[fv][pb] = 2;
                pager.markDirty(fv, seq_idx, lb);
            }

            const rslot = self.nodes.items[nid].offload_slot;
            try store.enqueuePromoteBlockSet(pager, layers, pblocks, rslot);
            try promoted_ram_slots.append(self.allocator, rslot);
            self.nodes.items[nid].tier = .vram;
            self.nodes.items[nid].offload_slot = vpage.NONE;
            if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
        }

        try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);

        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;
        for (matched_nids.items[0..bound_count], 0..) |nid, lb| {
            last_nid = nid;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = (lb + 1) * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = bound_count * BLOCK_SIZE,
            .matched_blocks = bound_count,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    fn containsNid(nids: []const u32, target: u32) bool {
        for (nids) |nid| {
            if (nid == target) return true;
        }
        return false;
    }

    fn spillColdestRamNodeToDisk(self: *RadixTree, store: *KvOffloadMod.KvOffloadStore, exclude_nids: []const u32) !bool {
        if (!store.hasDisk()) return false;
        var best_id: ?u32 = null;
        var best_tick: u64 = std.math.maxInt(u64);
        for (self.nodes.items, 0..) |n, idx| {
            const nid: u32 = @intCast(idx);
            if (!n.alive or n.tier != .ram or n.offload_slot == vpage.NONE) continue;
            if (containsNid(exclude_nids, nid)) continue;
            if (n.last_used_tick < best_tick) {
                best_tick = n.last_used_tick;
                best_id = nid;
            }
        }
        if (best_id == null and exclude_nids.len > 0) {
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (!n.alive or n.tier != .ram or n.offload_slot == vpage.NONE) continue;
                if (n.last_used_tick < best_tick) {
                    best_tick = n.last_used_tick;
                    best_id = nid;
                }
            }
        }
        const nid = best_id orelse return false;
        const dslot = try store.spillRamToDisk(self.nodes.items[nid].offload_slot);
        self.nodes.items[nid].tier = .disk;
        self.nodes.items[nid].offload_slot = dslot;
        if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
        self.offloaded_disk_blocks += 1;
        return true;
    }

    fn nodeCanDemote(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.tier != .vram) return false;
        const pblocks = self.nodePhysBlocks(nid);
        for (self.trackedLayers(), 0..) |fv, fi| {
            const pb = pblocks[fi];
            if (pb == KvPagerMod.TAP_NONE or pager.ref_counts[fv][pb] > 1) return false;
        }
        return true;
    }

    /// Demotes coldest unpinned VRAM RadixTree nodes to `store` (RAM, spilling oldest RAM to Disk if configured),
    /// freeing their VRAM physical blocks while preserving prefix tree nodes and snapshot metadata.
    pub fn demoteLruToOffload(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store: *KvOffloadMod.KvOffloadStore,
        target_blocks: usize,
    ) !usize {
        const layers = self.trackedLayers();
        var demoted: usize = 0;
        while (demoted < target_blocks) {
            var best_id: ?u32 = null;
            var best_tick: u64 = std.math.maxInt(u64);
            var best_is_leaf = false;
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (!self.nodeCanDemote(pager, nid)) continue;
                const is_leaf = (n.child_count == 0);
                if (n.last_used_tick < best_tick or (n.last_used_tick == best_tick and is_leaf and !best_is_leaf)) {
                    best_tick = n.last_used_tick;
                    best_id = nid;
                    best_is_leaf = is_leaf;
                }
            }
            const dem_id = best_id orelse break;

            if (store.freeRamSlots() == 0) {
                store.pollCompletions();
                if (store.freeRamSlots() == 0 and store.pending_batches.items.len > 0) {
                    try store.drainAll();
                }
                if (store.freeRamSlots() == 0) {
                    if (!try self.spillColdestRamNodeToDisk(store, &.{})) break;
                }
            }

            const pblocks = self.nodePhysBlocksMut(dem_id);
            const rslot = try store.offloadBlockSet(pager, layers, pblocks);
            self.nodes.items[dem_id].tier = .ram;
            self.nodes.items[dem_id].offload_slot = rslot;
            self.offloaded_ram_blocks += 1;

            for (layers, 0..) |fv, fi| {
                releasePagerSlot(pager, fv, pblocks[fi]);
                pblocks[fi] = KvPagerMod.TAP_NONE;
            }
            demoted += 1;
        }
        return demoted;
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

    fn nodeCanEvict(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32, include_offloaded: bool) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.child_count != 0) return false;
        if (!include_offloaded and node.tier != .vram) return false;
        if (node.tier == .vram) {
            const pblocks = self.nodePhysBlocks(nid);
            // Evictable only when the RadixTree itself is the sole remaining holder (ref_count <= 1)
            for (self.trackedLayers(), 0..) |fv, fi| {
                const pb = pblocks[fi];
                if (pb != KvPagerMod.TAP_NONE and pager.ref_counts[fv][pb] > 1) return false;
            }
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

    pub fn evictLruWithSnapsEx(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
        include_offloaded: bool,
    ) usize {
        const layers = self.trackedLayers();
        var freed: usize = 0;
        while (freed < target_blocks) {
            var best_id: ?u32 = null;
            var best_tick: u64 = std.math.maxInt(u64);
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (self.nodeCanEvict(pager, nid, include_offloaded) and n.last_used_tick < best_tick) {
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
            switch (node.tier) {
                .vram => {
                    const pblocks = self.nodePhysBlocksMut(ev_id);
                    for (layers, 0..) |fv, fi| {
                        releasePagerSlot(pager, fv, pblocks[fi]);
                        pblocks[fi] = KvPagerMod.TAP_NONE;
                    }
                },
                .ram => {
                    if (store_opt) |st| st.freeRamSlot(node.offload_slot);
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
                },
                .disk => {
                    if (store_opt) |st| st.freeDiskSlot(node.offload_slot);
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                },
                .none => {},
            }
            node.tier = .none;
            if (self.cached_blocks > 0) self.cached_blocks -= 1;
            freed += 1;
        }
        return freed;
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
        return self.evictLruWithSnapsEx(pager, null, target_blocks, freed_snaps, snap_alloc, false);
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain). Returns number of cached blocks freed.
    pub fn evictLru(self: *RadixTree, pager: *KvPagerMod.KvPager, target_blocks: usize) usize {
        return self.evictLruWithSnaps(pager, target_blocks, null, null);
    }

    pub fn clearAll(self: *RadixTree, pager: *KvPagerMod.KvPager) usize {
        return self.evictLru(pager, std.math.maxInt(usize));
    }

    pub fn clearAllWithOffload(self: *RadixTree, pager: *KvPagerMod.KvPager, store_opt: ?*KvOffloadMod.KvOffloadStore) usize {
        return self.evictLruWithSnapsEx(pager, store_opt, std.math.maxInt(usize), null, null, true);
    }
};

test "RadixTree prefix match, branching, collision-free verification, and zero-leak eviction" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{ .{ .window = 128 }, .{ .window = 0 } };
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{1});
    defer tree.deinit();

    var prompt_a: [48]u32 = undefined;
    var prompt_b: [48]u32 = undefined;
    for (0..48) |i| {
        prompt_a[i] = @intCast(100 + i);
        prompt_b[i] = if (i < 32) prompt_a[i] else @intCast(500 + i);
    }

    const start_free = pager.freeBlocksRemaining(1);
    try pager.ensureRangeAllLayers(0, 0, 48);
    _ = try tree.insertFromSeq(&pager, 0, &prompt_a, 0);
    pager.freeSequence(0);

    // Three cached blocks pinned by RadixTree
    try std.testing.expectEqual(@as(usize, 3), tree.cached_blocks);
    try std.testing.expectEqual(start_free - 3, pager.freeBlocksRemaining(1));

    // Match partial prefix of prompt_b (32 tokens = 2 blocks) -> bind to seq 1
    const mr = try tree.bindPrefixToSeq(&pager, 1, &prompt_b);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    try std.testing.expectEqual(@as(usize, 2), mr.matched_blocks);

    // Pinned blocks (0, 1) cannot be evicted while seq 1 holds ref_count=2; leaf block 2 CAN evict!
    const freed1 = tree.evictLru(&pager, 3);
    try std.testing.expectEqual(@as(usize, 1), freed1);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);

    // Release seq 1, then clearAll() returns all physical blocks cleanly with zero leaks!
    pager.freeSequence(1);
    const freed2 = tree.clearAll(&pager);
    try std.testing.expectEqual(@as(usize, 2), freed2);
    try std.testing.expectEqual(start_free, pager.freeBlocksRemaining(1));
}

test "RadixTree evictLruWithSnaps collects released snapshot slots and detachSnapshotSlot clears without evicting KV" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{ .{ .window = 128 }, .{ .window = 0 } };
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{1});
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(1000 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt, 3);
    pager.freeSequence(0);

    // Detach slot 3 keeps KV blocks pinned (2 blocks remain)
    tree.detachSnapshotSlot(3);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);
    try std.testing.expectEqual(@as(?u32, null), tree.matchPrefix(&prompt).snapshot_slot);

    // Re-pin slot 5 on leaf node and test evictLruWithSnaps collection
    _ = try tree.insertFromSeq(&pager, 0, &.{}, null); // no-op safety check
    const leaf_id = tree.matchPrefix(&prompt).last_node_id.?;
    tree.nodes.items[leaf_id].pinned_snapshot_slot = 5;

    var released = std.ArrayList(u32).empty;
    defer released.deinit(allocator);
    const ev = tree.evictLruWithSnaps(&pager, 1, &released, allocator);
    try std.testing.expectEqual(@as(usize, 1), ev);
    try std.testing.expectEqualSlices(u32, &.{5}, released.items);
    _ = tree.clearAll(&pager);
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
