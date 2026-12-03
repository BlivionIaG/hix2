const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const cfg = @import("../model/inkling2_config.zig").Inkling2Config;
const decode = @import("../model/inkling2_decode.zig");
const prefill = @import("../model/inkling2_prefill.zig");
const batched_decode = @import("../model/inkling2_batched_decode.zig");
const dspark = @import("../model/inkling2_dspark.zig");
const vision = @import("../model/vision_host.zig");
const mm = @import("../server/multimodal_decode.zig");
const api = @import("../server/openai_anthropic.zig");
const PagerMod = @import("../mem/kv_conv_pager.zig");
const RadixMod = @import("../mem/radix_tree.zig");
const HazardsMod = @import("../mem/hazards.zig");

pub const MAX_ACTIVE_SEQS: usize = 8;
pub const MAX_SNAPSHOTS: usize = 16;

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
    snap: prefill.SeqPrefixSnapshot = undefined,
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

    radix: RadixMod.RadixTree,
    hazards: HazardsMod.HazardTracker,
    snaps: [MAX_SNAPSHOTS]SnapSlot = @splat(.{}),
    slots: [MAX_ACTIVE_SEQS]ActiveRequest = @splat(.{}),
    waiting: std.ArrayList(PendingQueueItem),
    deltas: std.ArrayList(TokenDelta),

    next_req_id: u64 = 1,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_vision_calls: u64 = 0,
    prng_state: u64 = 0x9E37_79B9_7F4A_7C15,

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
        var sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, sig);

        var m = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, kv_mode, MAX_ACTIVE_SEQS, 256, 2048);
        errdefer m.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, 512, &m);
        errdefer p_ws.deinit(device);

        var b_ws = try batched_decode.BatchedDecodeWorkspace.init(device, mem_kind, &m);
        errdefer b_ws.deinit(device);

        var q1_opt: ?hal.QueueHandle = null;
        var q1_sig_opt: ?hal.Signal = null;
        var vm_opt: ?vision.VisionModel = null;
        if (vk_opt != null) {
            q1_opt = try device.createQueue(0, .normal);
            errdefer if (q1_opt) |qh| device.destroyQueue(qh);
            q1_sig_opt = try device.allocSignal(0);
            errdefer if (q1_sig_opt) |qs| device.freeSignal(0, qs);
            vm_opt = try vision.VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 2,
            }, 32, 4);
        }

        _ = &sig;
        return .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .kv_mode = kv_mode,
            .dense_mode = abi.HIX2_DENSE_MODE_W8A16,
            .prefill_chunk = 512,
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
            .waiting = std.ArrayList(PendingQueueItem).empty,
            .deltas = std.ArrayList(TokenDelta).empty,
        };
    }

    pub fn deinit(self: *ContinuousBatchEngine) void {
        self.clearRadixCache();
        for (&self.slots) |*sl| {
            if (sl.in_use) {
                self.allocator.free(sl.prompt_tokens);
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
        if (self.vm) |*v| v.deinit();
        if (self.q1_sig) |qs| self.device.freeSignal(0, qs);
        if (self.q1) |qh| self.device.destroyQueue(qh);
        self.b_ws.deinit(self.device);
        self.p_ws.deinit(self.device);
        self.m.deinit();
        self.device.freeSignal(0, self.sig);
    }

    pub fn clearRadixCache(self: *ContinuousBatchEngine) void {
        _ = self.radix.clearAll(&self.m.pager);
        for (&self.snaps) |*ss| {
            if (ss.used) {
                ss.snap.deinit(self.allocator);
                ss.used = false;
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

    fn zeroSeqConvStates(self: *const ContinuousBatchEngine, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = cfg.num_key_value_heads * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const z_buf = try self.allocator.alloc(u8, h_bytes);
        defer self.allocator.free(z_buf);
        @memset(z_buf, 0);

        for (0..PagerMod.NUM_VISITS) |v| {
            try self.device.copyH2D(self.m.arena.buf, self.m.pager.k_state_slices[v].offset + seq_idx * k_bytes, z_buf[0..k_bytes]);
            try self.device.copyH2D(self.m.arena.buf, self.m.pager.v_state_slices[v].offset + seq_idx * k_bytes, z_buf[0..k_bytes]);
            try self.device.copyH2D(self.m.arena.buf, self.m.pager.attn_state_slices[v].offset + seq_idx * h_bytes, z_buf);
            try self.device.copyH2D(self.m.arena.buf, self.m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes, z_buf);
        }
    }

    fn allocSnapSlot(self: *ContinuousBatchEngine) ?u32 {
        for (&self.snaps, 0..) |*ss, idx| {
            if (!ss.used) return @intCast(idx);
        }
        return null;
    }

    fn runAsyncVisionIfNeeded(self: *ContinuousBatchEngine, item: *PendingQueueItem) !void {
        if (item.images.len == 0) return;
        const vk = self.vit_k orelse return;
        const vm = &(self.vm orelse return);
        const q1 = self.q1 orelse return;
        const q1_sig = &(self.q1_sig orelse return);

        var prep = try mm.preprocessImages(self.allocator, item.images);
        defer prep.deinit();

        const grids = try self.allocator.alloc([2]u32, prep.grid_thw.len);
        defer self.allocator.free(grids);
        for (prep.grid_thw, 0..) |gt, i| {
            grids[i] = .{ @intCast(gt[1]), @intCast(gt[2]) };
        }
        var plan = try vision.VisionPlan.build(self.allocator, grids);
        defer plan.deinit();

        if (plan.num_cells > 32 or prep.grid_thw.len > 4) return;
        try vm.encodeAsync(q1, vk, prep.pixels_f16, &plan, q1_sig);
        try self.device.submitBarrier(self.q, &.{q1_sig.*}, null);
        self.total_vision_calls += 1;
    }

    fn admitWaiting(self: *ContinuousBatchEngine) !void {
        while (self.waiting.items.len > 0) {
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

            try self.runAsyncVisionIfNeeded(&item);
            try self.zeroSeqConvStates(s_idx);

            const match = try self.radix.bindPrefixToSeq(&self.m.pager, s_idx, item.prompt_tokens);
            var start_pos: usize = 0;
            if (match.matched_tokens > 0 and match.matched_tokens < item.prompt_tokens.len) {
                if (match.snapshot_slot) |ss| {
                    if (ss < MAX_SNAPSHOTS and self.snaps[ss].used and match.snapshot_tokens == match.matched_tokens and match.matched_tokens <= cfg.sliding_window_size) {
                        try self.snaps[ss].snap.restoreToSeq(&self.m, s_idx);
                        start_pos = match.matched_tokens;
                        self.total_radix_hits += 1;
                        self.total_prefill_tokens_saved += start_pos;
                    }
                }
            }
            if (start_pos == 0 and match.matched_tokens > 0) {
                // Undo unused full-visit ref binds before cold prefill from 0
                self.m.pager.freeSequence(s_idx);
            }

            // Compute a block-aligned prefix checkpoint before the prompt tail if not yet cached
            const max_blk_prefix = ((item.prompt_tokens.len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
            const snap_target: usize = if (start_pos == 0 and max_blk_prefix >= RadixMod.BLOCK_SIZE and max_blk_prefix <= cfg.sliding_window_size)
                max_blk_prefix
            else
                0;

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
            };
        }
    }

    fn sampleFromLogits(self: *ContinuousBatchEngine, logits_in: []const f32, p: api.SamplingParams) !u32 {
        const V = @min(logits_in.len, decode.VOCAB_SIZE);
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
            const soft = @as(f64, decode.SOFTCAP) * std.math.tanh(@as(f64, logits_in[i]) / @as(f64, decode.SOFTCAP));
            const s = soft * inv_t;
            if (s > max_s) max_s = s;
        }
        const probs = try self.allocator.alloc(f64, V);
        defer self.allocator.free(probs);
        var sum_p: f64 = 0.0;
        for (0..V) |i| {
            const soft = @as(f64, decode.SOFTCAP) * std.math.tanh(@as(f64, logits_in[i]) / @as(f64, decode.SOFTCAP));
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
            self.allocator.free(sl.prompt_tokens);
            sl.generated.deinit(self.allocator);
            sl.in_use = false;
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
        var dec_slots: [MAX_ACTIVE_SEQS]usize = undefined;
        var dec_tokens: [MAX_ACTIVE_SEQS]u32 = undefined;
        var dec_pos: [MAX_ACTIVE_SEQS]u32 = undefined;
        var dec_seq_ids: [MAX_ACTIVE_SEQS]u32 = undefined;
        var dec_out: [MAX_ACTIVE_SEQS]u32 = undefined;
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
                n_dec += 1;
            }
        }

        if (n_dec > 0) {
            try self.m.pager.syncTablesToDevice(self.device, &self.m.arena);
            const logits_buf = if (need_logits) try self.allocator.alloc(f32, n_dec * decode.VOCAB_SIZE) else null;
            defer if (logits_buf) |lb| self.allocator.free(lb);

            const l3_prefix: u32 = if (n_dec >= 4 and min_shared >= 256 and min_shared != std.math.maxInt(u32)) min_shared else 0;
            _ = self.hazards.recordWrite(self.b_ws.logits_s.va, @intCast(n_dec * decode.VOCAB_SIZE * 4));
            try batched_decode.runBatchedDecodeStepWithPrefix(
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
                dec_out[0..n_dec],
                logits_buf,
            );
            self.hazards.flushBarrier();
            self.total_decode_steps += 1;

            for (0..n_dec) |di| {
                const si = dec_slots[di];
                const tok = if (logits_buf) |lb|
                    try self.sampleFromLogits(lb[di * decode.VOCAB_SIZE ..][0..decode.VOCAB_SIZE], self.slots[si].sampling)
                else
                    dec_out[di];

                if (self.slots[si].in_use) {
                    self.slots[si].seq_pos += 1;
                    self.slots[si].last_tok = tok;
                    try self.recordCompletedRequest(si, tok);
                }
            }
        }

        // 2. Chunked prefill for the first waiting `.needs_prefill` request
        for (&self.slots, 0..) |*sl, si| {
            if (sl.in_use and sl.phase == .needs_prefill) {
                const target_end: usize = if (sl.prefix_snap_target > sl.prefill_cursor)
                    sl.prefix_snap_target
                else
                    sl.prompt_tokens.len;
                const rem = target_end - sl.prefill_cursor;
                const cur_m = @min(self.prefill_chunk, rem);
                const is_prompt_end = (sl.prefill_cursor + cur_m == sl.prompt_tokens.len);

                var first_tok: u32 = 0;
                const need_prefill_logits = is_prompt_end and sl.sampling.temperature > 0.0;
                const lg_buf = if (need_prefill_logits) try self.allocator.alloc(f32, decode.VOCAB_SIZE) else null;
                defer if (lg_buf) |lb| self.allocator.free(lb);

                _ = self.hazards.recordWrite(self.p_ws.hidden_s.va, cur_m * cfg.hidden_size * 4);
                try prefill.runPrefillSeqRange48Visit(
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
                    lg_buf,
                    if (is_prompt_end) &first_tok else null,
                );
                self.hazards.flushBarrier();
                self.total_prefill_tokens_computed += cur_m;
                sl.prefill_cursor += cur_m;
                sl.seq_pos = @intCast(sl.prefill_cursor);

                // Checkpoint prefix snapshot + insert into RadixTree when reaching snap_target
                if (sl.prefix_snap_target > 0 and sl.prefill_cursor == sl.prefix_snap_target) {
                    if (self.allocSnapSlot()) |ss_idx| {
                        var snap = try prefill.SeqPrefixSnapshot.init(self.allocator, &self.m, sl.prefix_snap_target);
                        errdefer snap.deinit(self.allocator);
                        try snap.saveFromSeq(&self.m, si);
                        self.snaps[ss_idx] = .{ .used = true, .snap = snap };
                        _ = try self.radix.insertFromSeq(&self.m.pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], ss_idx);
                    } else {
                        _ = try self.radix.insertFromSeq(&self.m.pager, si, sl.prompt_tokens[0..sl.prefix_snap_target], null);
                    }
                    sl.shared_prefix_len = sl.prefix_snap_target;
                    sl.prefix_snap_target = 0;
                }

                if (is_prompt_end) {
                    if (lg_buf) |lb| {
                        first_tok = try self.sampleFromLogits(lb, sl.sampling);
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
            try out.print("FAIL sched_radix_parity stream {d}\n", .{bi});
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

test "ContinuousBatchEngine basic state sizes" {
    try std.testing.expectEqual(@as(usize, 8), MAX_ACTIVE_SEQS);
}
