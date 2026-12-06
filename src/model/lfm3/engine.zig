//! LFM3-Omni text engine behind `EngineBackend`: request slots (one `SeqState` each) stepped round-robin on the
//! shared `Runner`. Prefill runs in `max_chunk`-token chunks on the tiled path; decode is one token per slot per step.
//! No prefix cache yet (the conv rings need a state snapshot per cached prefix); `clearRadixCache` is a no-op.
const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

/// Upper bound of the VRAM `loadWeights` consumes (measured 3.2 GiB for the text backbone).
/// Largest decode batch per step (rows of the batched GEMV head are limited by `Runner.max_batch`).
pub const max_batch_slots = 16;

const weights_budget: usize = 3584 * 1024 * 1024;

pub const EngineConfig = struct {
    max_seq_len: u32 = 32768,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "lfm3",
};

/// VRAM the engine will take: weights + activations + one `SeqState` per slot.
pub fn estimateVramBytes(cfg: EngineConfig) usize {
    return weights_budget + runner.Runner.bytes(cfg.max_chunk, @intCast(cfg.max_active_seqs)) + @as(usize, cfg.max_chunk) * C.hidden * 2 +
        cfg.max_active_seqs * runner.SeqState.bytes(cfg.max_seq_len) + 4 * 1024 * 1024;
}

const Waiting = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const Slot = struct {
    state: runner.SeqState,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
};

pub const Lfm3Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    arena: arena_mod.VramArena,
    rn: runner.Runner,
    h: arena_mod.VramSlice,
    slots: []Slot,
    waiting: std.ArrayList(Waiting) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_count: u8 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: EngineConfig,
    ) !*Lfm3Engine {
        const eng = try allocator.create(Lfm3Engine);
        errdefer allocator.destroy(eng);
        eng.* = undefined;
        eng.allocator = allocator;
        eng.device = device;
        eng.cfg = cfg;
        eng.waiting = .empty;
        eng.deltas = .empty;
        eng.next_req_id = 1;
        eng.eos_ids = .{ 0, 0, 0, 0 };
        eng.eos_count = 0;
        eng.total_prefill_tokens_computed = 0;
        eng.total_decode_steps = 0;
        eng.total_requests_completed = 0;
        eng.total_requests_cancelled = 0;

        const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
        eng.arena = try arena_mod.VramArena.init(device, 0, estimateVramBytes(cfg), mem_kind);
        errdefer eng.arena.deinit(device);
        {
            var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer pack.deinit();
            const w = try runner.loadWeights(allocator, device, &eng.arena, &pack);
            eng.rn = try runner.Runner.init(allocator, device, q, sig, k, w, &eng.arena, cfg.max_chunk, @intCast(cfg.max_active_seqs));
        }
        eng.h = try eng.arena.alloc(@as(usize, cfg.max_chunk) * C.hidden * 2, 256);
        eng.slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(eng.slots);
        for (eng.slots) |*sl| {
            sl.* = .{ .state = try runner.SeqState.init(allocator, device, &eng.arena, cfg.max_seq_len) };
        }
        return eng;
    }

    pub fn deinit(self: *Lfm3Engine) void {
        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| sl.history.deinit(self.allocator);
        self.allocator.free(self.slots);
        self.arena.deinit(self.device);
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *Lfm3Engine, ids: []const u32) void {
        var n: u8 = 0;
        for (ids) |id| {
            if (std.mem.indexOfScalar(u32, self.eos_ids[0..n], id) != null) continue;
            if (n < self.eos_ids.len) {
                self.eos_ids[n] = id;
                n += 1;
            }
        }
        self.eos_count = n;
    }

    fn isEos(self: *const Lfm3Engine, req_eos: ?u32, tok: u32) bool {
        if (req_eos) |re| if (tok == re) return true;
        return std.mem.indexOfScalar(u32, self.eos_ids[0..self.eos_count], tok) != null;
    }

    pub fn enqueue(
        self: *Lfm3Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        // io_uring_http frees `images` ONLY on enqueue error; reject non-empty images cleanly.
        if (images.len > 0) return error.VisionNotSupportedYet;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;
        for (prompt_tokens) |t| if (t >= C.vocab_size) return error.InvalidToken;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        const req_id = self.next_req_id;
        self.next_req_id += 1;
        try self.waiting.append(self.allocator, .{ .req_id = req_id, .prompt_tokens = copy, .sampling = sampling, .eos_token_id = eos_token_id });
        return req_id;
    }

    pub fn cancelRequest(self: *Lfm3Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.deltas.append(self.allocator, .{
                    .req_id = req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = "cancelled",
                    .prompt_tokens = sl.prompt_len,
                    .completion_tokens = sl.generated_count,
                }) catch {};
                sl.in_use = false;
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn admitWaiting(self: *Lfm3Engine) !void {
        while (self.waiting.items.len > 0) {
            const sl = for (self.slots) |*s| {
                if (!s.in_use) break s;
            } else break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);
            try sl.state.reset(self.allocator, self.device, &self.arena);
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = 0;
            sl.generated_count = 0;
        }
    }

    fn uniform(sl: *const Slot) f32 {
        return if (sl.sampling.temperature > 0.0) util.sampling.randU01FromSeed(sl.sampling.seed, sl.generated_count) else 0.0;
    }

    /// Prefill `toks` of `sl` at `start_pos`; returns the sampled next token when `want_tok`.
    fn prefillChunk(self: *Lfm3Engine, sl: *Slot, toks: []const u32, start_pos: u32, want_tok: bool) !u32 {
        const m: u32 = @intCast(toks.len);
        try self.rn.embed(&self.arena, toks, self.h.va);
        try self.rn.forward(&sl.state, self.h.va, m, start_pos, null);
        if (!want_tok) return 0;
        var out: [1]u32 = undefined;
        try self.rn.sampleRows(self.h.va + @as(u64, m - 1) * C.hidden * 2, &.{sl.sampling}, &.{uniform(sl)}, &out);
        return out[0];
    }

    /// One decode token for every slot in `batch`, as a single batched forward.
    fn decodeBatch(self: *Lfm3Engine, batch: []const *Slot) !void {
        var ids: [max_batch_slots]u32 = undefined;
        var refs: [max_batch_slots]runner.SeqRef = undefined;
        var sps: [max_batch_slots]api.SamplingParams = undefined;
        var us: [max_batch_slots]f32 = undefined;
        var out: [max_batch_slots]u32 = undefined;
        for (batch, 0..) |sl, i| {
            ids[i] = sl.history.items[sl.history.items.len - 1];
            refs[i] = .{ .st = &sl.state, .start_pos = @intCast(sl.processed_pos), .rows = 1 };
            sps[i] = sl.sampling;
            us[i] = uniform(sl);
        }
        const n = batch.len;
        try self.rn.embed(&self.arena, ids[0..n], self.h.va);
        try self.rn.forwardBatch(refs[0..n], self.h.va, null);
        try self.rn.sampleRows(self.h.va, sps[0..n], us[0..n], out[0..n]);
        for (batch, 0..) |sl, i| {
            sl.processed_pos += 1;
            self.total_decode_steps += 1;
            try self.record(sl, out[i]);
        }
    }

    pub fn step(self: *Lfm3Engine) !bool {
        try self.admitWaiting();
        // Slots already decoding at the start of the step join one batched decode; the rest prefill a chunk.
        var batch: [max_batch_slots]*Slot = undefined;
        var nb: usize = 0;
        for (self.slots) |*sl| {
            if (sl.in_use and sl.processed_pos >= sl.prompt_len and nb < max_batch_slots) {
                batch[nb] = sl;
                nb += 1;
            }
        }
        var did_work = nb > 0;
        for (self.slots) |*sl| {
            if (!sl.in_use or sl.processed_pos >= sl.prompt_len) continue;
            did_work = true;
            const chunk_len = @min(@as(usize, self.cfg.max_chunk), sl.prompt_len - sl.processed_pos);
            const is_last = sl.processed_pos + chunk_len == sl.prompt_len;
            const tok = try self.prefillChunk(sl, sl.history.items[sl.processed_pos..][0..chunk_len], @intCast(sl.processed_pos), is_last and sl.sampling.max_tokens > 0);
            sl.processed_pos += chunk_len;
            self.total_prefill_tokens_computed += chunk_len;
            if (!is_last) continue;
            if (sl.sampling.max_tokens == 0) {
                try self.deltas.append(self.allocator, .{ .req_id = sl.req_id, .token_id = 0, .finished = true, .finish_reason = "length", .prompt_tokens = sl.prompt_len, .completion_tokens = 0 });
                sl.in_use = false;
                self.total_requests_completed += 1;
            } else {
                try self.record(sl, tok);
            }
        }
        if (nb > 0) try self.decodeBatch(batch[0..nb]);
        return did_work;
    }

    fn record(self: *Lfm3Engine, sl: *Slot, tok: u32) !void {
        sl.generated_count += 1;
        const hit_eos = self.isEos(sl.eos_token_id, tok);
        const hit_len = sl.generated_count >= sl.sampling.max_tokens or sl.history.items.len + 1 >= self.cfg.max_seq_len;
        const finished = hit_eos or hit_len;
        if (!finished) try sl.history.append(self.allocator, tok);
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = finished,
            .finish_reason = if (hit_eos) "stop" else if (hit_len) "length" else "",
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
        });
        if (finished) {
            sl.in_use = false;
            self.total_requests_completed += 1;
        }
    }

    pub fn takeDeltas(self: *Lfm3Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Lfm3Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const Lfm3Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| active += @intFromBool(sl.in_use);
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    pub fn modelInfo(self: *const Lfm3Engine) backend_mod.ModelInfo {
        return .{
            .arch = .lfm3_omni,
            .quant_format = .none,
            .chat_template = .lfm3,
            .vocab_size = C.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos_ids,
            .eos_token_count = self.eos_count,
        };
    }

    fn vtEnqueue(ptr: *anyopaque, prompt_tokens: []const u32, images: []mm.DecodedImage, sampling: api.SamplingParams, eos_token_id: ?u32) anyerror!u64 {
        const self: *Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.enqueue(prompt_tokens, images, sampling, eos_token_id);
    }
    fn vtCancel(ptr: *anyopaque, req_id: u64) bool {
        const self: *Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.cancelRequest(req_id);
    }
    fn vtStep(ptr: *anyopaque) anyerror!bool {
        const self: *Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.step();
    }
    fn vtTakeDeltas(ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]backend_mod.TokenDelta {
        const self: *Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.takeDeltas(allocator);
    }
    fn vtHasActiveWork(ptr: *const anyopaque) bool {
        const self: *const Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.hasActiveWork();
    }
    fn vtSnapshotMetrics(ptr: *const anyopaque) api.EngineMetricsSnapshot {
        const self: *const Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.snapshotMetrics();
    }
    fn vtModelInfo(ptr: *const anyopaque) backend_mod.ModelInfo {
        const self: *const Lfm3Engine = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }
    fn vtClearRadixCache(ptr: *anyopaque) void {
        _ = ptr;
    }

    const VTABLE = backend_mod.EngineBackend.VTable{
        .enqueue = vtEnqueue,
        .cancelRequest = vtCancel,
        .step = vtStep,
        .takeDeltas = vtTakeDeltas,
        .hasActiveWork = vtHasActiveWork,
        .snapshotMetrics = vtSnapshotMetrics,
        .modelInfo = vtModelInfo,
        .clearRadixCache = vtClearRadixCache,
    };

    pub fn backend(self: *Lfm3Engine) backend_mod.EngineBackend {
        return .{ .ptr = self, .vtable = &VTABLE };
    }
};
