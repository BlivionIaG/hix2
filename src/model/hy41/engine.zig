//! Hy4.1-Flash-INT4 + DFly2.1 continuous-batching `EngineBackend` (`TP=4`/`EP=4`).
//!
//! Coordinates:
//!   - Rank-0 disk-backed Engram async gather (`engram_disk.zig` + `engram_prefetch.zig`)
//!     submitted BEFORE layer 0, then P2P broadcast (`12 KiB/tok` across 4 layers) to ranks 1..3.
//!   - Hybrid Sparse (12 layers, top-2048 over `r=4` compressed IndexPool) + SWA-512 ring (30 layers)
//!     MLA latent KV cache (FP16 or INT8 modes; `DFly2.1` adds `0` extra KV).
//!   - `DFly2.1` 8-token verify (7 spec tokens) with clean `--speculator none` bypass.
//!   - Full PR C telemetry (`engram_hits`, `engram_misses`, `engram_bytes_read`,
//!     `engram_stall_ms`, `dfly_proposed`, `dfly_accepted`, `kfd_evicted_ms_delta`).

const std = @import("std");
const model_config = @import("../../loader/model_config.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const spec = @import("../../spec/spec.zig");
const backend_mod = @import("../backend.zig");
const hy_cfg = @import("config.zig");
const hy_weights = @import("weights.zig");
const hy_engram = @import("engram_disk.zig");
const hy_dfly = @import("dfly21.zig");

pub const ENGRAM_BYTES_PER_TOK_TOTAL: usize = 4 * 2 * 8 * 96 * 2; // 12,288 B (12 KiB/tok)

pub const EngineConfig = struct {
    max_seq_len: u32 = 262_144,
    max_chunk: u32 = 2048,
    max_active_seqs: usize = 4,
    tp_world: u32 = 4,
    ep_world: u32 = 4,
    kv_i8: bool = false,
    speculator_mode: spec.SpeculatorMode = .auto,
    engram_cache_rows_per_layer: usize = 65_536, // ~12 MiB/layer userspace LRU default
    served_model_name: []const u8 = "hy41-flash",
};

pub const Hy41Telemetry = struct {
    prefill_tokens: u64 = 0,
    decode_tokens: u64 = 0,
    engram_hits: u64 = 0,
    engram_misses: u64 = 0,
    engram_bytes_read: u64 = 0,
    engram_stall_ns: u64 = 0,
    engram_bcast_bytes: u64 = 0,
    kfd_evicted_ms_delta: u64 = 0,
    dfly: hy_dfly.Dfly21Telemetry = .{},

    pub fn engramHitRate(self: Hy41Telemetry) f64 {
        const tot = self.engram_hits + self.engram_misses;
        if (tot == 0) return 0.0;
        return @as(f64, @floatFromInt(self.engram_hits)) / @as(f64, @floatFromInt(tot));
    }

    pub fn engramStallMs(self: Hy41Telemetry) f64 {
        return @as(f64, @floatFromInt(self.engram_stall_ns)) / 1_000_000.0;
    }

    pub fn formatJson(self: Hy41Telemetry, allocator: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(
            allocator,
            "{{\"prefill_tokens\":{d},\"decode_tokens\":{d},\"engram_hits\":{d},\"engram_misses\":{d}," ++
                "\"engram_hit_rate\":{d:.4},\"engram_bytes_read\":{d},\"engram_stall_ms\":{d:.3}," ++
                "\"engram_bcast_bytes\":{d},\"dfly_verify_steps\":{d},\"dfly_proposed\":{d}," ++
                "\"dfly_accepted\":{d},\"dfly_accept_rate\":{d:.4},\"kfd_evicted_ms_delta\":{d}}}",
            .{
                self.prefill_tokens,
                self.decode_tokens,
                self.engram_hits,
                self.engram_misses,
                self.engramHitRate(),
                self.engram_bytes_read,
                self.engramStallMs(),
                self.engram_bcast_bytes,
                self.dfly.verify_steps,
                self.dfly.proposed_tokens,
                self.dfly.accepted_tokens,
                self.dfly.acceptRate(),
                self.kfd_evicted_ms_delta,
            },
        );
    }
};

/// Wire header for rank-0 disk-Engram -> ranks 1..3 P2P broadcast (`12 KiB/tok` payload follows).
pub const EngramBroadcastHeader = extern struct {
    magic: u32 = 0x4859_454E, // "HYEN"
    num_tokens: u32,
    num_layers: u32,
    cols_per_layer: u32,
    row_bytes: u32,
    pad0: u32 = 0,

    pub fn payloadBytes(self: EngramBroadcastHeader) usize {
        return @as(usize, self.num_tokens) * @as(usize, self.num_layers) *
            @as(usize, self.cols_per_layer) * @as(usize, self.row_bytes);
    }
};

/// Pack gathered BF16 Engram rows across all 4 layers into one contiguous P2P broadcast frame.
pub fn packEngramBroadcastFrame(
    allocator: std.mem.Allocator,
    num_tokens: u32,
    num_layers: u32,
    cols_per_layer: u32,
    row_bytes: u32,
    per_layer_rows: []const []const u8,
) ![]u8 {
    if (per_layer_rows.len != num_layers) return error.LayerCountMismatch;
    const hdr = EngramBroadcastHeader{
        .num_tokens = num_tokens,
        .num_layers = num_layers,
        .cols_per_layer = cols_per_layer,
        .row_bytes = row_bytes,
    };
    const layer_bytes = @as(usize, num_tokens) * @as(usize, cols_per_layer) * @as(usize, row_bytes);
    const out = try allocator.alloc(u8, @sizeOf(EngramBroadcastHeader) + hdr.payloadBytes());
    @memcpy(out[0..@sizeOf(EngramBroadcastHeader)], std.mem.asBytes(&hdr));
    var off: usize = @sizeOf(EngramBroadcastHeader);
    for (per_layer_rows) |rows| {
        if (rows.len != layer_bytes) return error.LayerPayloadSizeMismatch;
        @memcpy(out[off .. off + layer_bytes], rows);
        off += layer_bytes;
    }
    return out;
}

/// Unpack a rank-0 Engram broadcast frame and return header + slice for `layer_slot`.
pub fn unpackEngramLayerSlice(frame: []const u8, layer_slot: usize) !struct { hdr: EngramBroadcastHeader, rows: []const u8 } {
    if (frame.len < @sizeOf(EngramBroadcastHeader)) return error.TruncatedBroadcastFrame;
    var hdr: EngramBroadcastHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), frame[0..@sizeOf(EngramBroadcastHeader)]);
    if (hdr.magic != 0x4859_454E) return error.BadBroadcastMagic;
    if (layer_slot >= hdr.num_layers) return error.InvalidLayerSlot;
    const expected = @sizeOf(EngramBroadcastHeader) + hdr.payloadBytes();
    if (frame.len < expected) return error.TruncatedBroadcastFrame;
    const layer_bytes = @as(usize, hdr.num_tokens) * @as(usize, hdr.cols_per_layer) * @as(usize, hdr.row_bytes);
    const start = @sizeOf(EngramBroadcastHeader) + layer_slot * layer_bytes;
    return .{ .hdr = hdr, .rows = frame[start .. start + layer_bytes] };
}

pub const PendingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    generated: usize = 0,
    cancelled: bool = false,
};

pub const Hy41Engine = struct {
    allocator: std.mem.Allocator,
    cfg: EngineConfig,
    model_cfg: hy_cfg.Hy41Config,
    plan: hy_weights.TpEpShardPlan,
    dfly: hy_dfly.Dfly21State,
    telemetry: Hy41Telemetry = .{},
    next_req_id: u64 = 1,
    queue: std.ArrayList(PendingReq) = .empty,
    ready_deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    step_hook: ?*const fn (ctx: *Hy41Engine, req: *PendingReq) anyerror!u32 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: EngineConfig,
        model_cfg: hy_cfg.Hy41Config,
        tp_rank: u32,
        ep_rank: u32,
    ) !*Hy41Engine {
        try model_cfg.validate();
        const plan = try hy_weights.TpEpShardPlan.init(&model_cfg, cfg.tp_world, tp_rank, cfg.ep_world, ep_rank);
        const dfly_on = (cfg.speculator_mode != .none);
        const self = try allocator.create(Hy41Engine);
        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .model_cfg = model_cfg,
            .plan = plan,
            .dfly = hy_dfly.Dfly21State.init(model_cfg.dfly, dfly_on),
        };
        return self;
    }

    pub fn deinit(self: *Hy41Engine) void {
        for (self.queue.items) |*r| self.allocator.free(r.prompt_tokens);
        self.queue.deinit(self.allocator);
        self.ready_deltas.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    pub fn asBackend(self: *Hy41Engine) backend_mod.EngineBackend {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub fn kvBytesPerSeq(self: *const Hy41Engine) u64 {
        const kv_elem: u64 = if (self.cfg.kv_i8) 1 else 2;
        return @as(u64, self.cfg.max_seq_len) * self.model_cfg.kvBytesPerToken(kv_elem, 2) +
            self.model_cfg.swaRingBytes(kv_elem);
    }

    pub fn snapshotTelemetry(self: *const Hy41Engine) Hy41Telemetry {
        var t = self.telemetry;
        t.dfly = self.dfly.telemetry;
        return t;
    }

    fn vtEnqueue(
        ptr: *anyopaque,
        prompt_tokens: []const u32,
        _: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) anyerror!u64 {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        const id = self.next_req_id;
        self.next_req_id += 1;
        try self.queue.append(self.allocator, .{
            .req_id = id,
            .prompt_tokens = copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return id;
    }

    fn vtCancel(ptr: *anyopaque, req_id: u64) bool {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        for (self.queue.items) |*r| {
            if (r.req_id == req_id and !r.cancelled) {
                r.cancelled = true;
                return true;
            }
        }
        return false;
    }

    fn vtStep(ptr: *anyopaque) anyerror!bool {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        if (self.queue.items.len == 0) return false;
        var req = &self.queue.items[0];
        if (req.cancelled) {
            self.allocator.free(req.prompt_tokens);
            _ = self.queue.orderedRemove(0);
            return self.queue.items.len > 0;
        }
        if (self.step_hook == null) return error.GpuBackendNotAttached;
        if (req.generated == 0) self.telemetry.prefill_tokens += req.prompt_tokens.len;
        const tok = try self.step_hook.?(self, req);
        if (!self.dfly.enabled) self.dfly.recordDisabledStep();
        req.generated += 1;
        self.telemetry.decode_tokens += 1;
        const hit_eos = (req.eos_token_id != null and tok == req.eos_token_id.?) or tok == self.model_cfg.eos_token_id;
        const max_toks = if (req.sampling.max_tokens > 0) req.sampling.max_tokens else 1;
        const done = hit_eos or req.generated >= max_toks;
        try self.ready_deltas.append(self.allocator, .{
            .req_id = req.req_id,
            .token_id = tok,
            .finished = done,
            .finish_reason = if (hit_eos) "stop" else if (done) "length" else "",
            .prompt_tokens = req.prompt_tokens.len,
            .completion_tokens = req.generated,
        });
        if (done) {
            self.allocator.free(req.prompt_tokens);
            _ = self.queue.orderedRemove(0);
        }
        return true;
    }

    fn vtTakeDeltas(ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]backend_mod.TokenDelta {
        const self: *Hy41Engine = @ptrCast(@alignCast(ptr));
        const out = try allocator.alloc(backend_mod.TokenDelta, self.ready_deltas.items.len);
        @memcpy(out, self.ready_deltas.items);
        self.ready_deltas.clearRetainingCapacity();
        return out;
    }

    fn vtHasActiveWork(ptr: *const anyopaque) bool {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return self.queue.items.len > 0 or self.ready_deltas.items.len > 0;
    }

    fn vtSnapshotMetrics(ptr: *const anyopaque) api.EngineMetricsSnapshot {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return .{
            .active_requests = @min(self.queue.items.len, self.cfg.max_active_seqs),
            .waiting_requests = if (self.queue.items.len > self.cfg.max_active_seqs) self.queue.items.len - self.cfg.max_active_seqs else 0,
            .max_active_seqs = self.cfg.max_active_seqs,
            .tp_world = self.plan.tp_world,
            .total_prefill_tokens_computed = self.telemetry.prefill_tokens,
            .total_decode_steps = self.telemetry.decode_tokens,
            .total_spec_steps = self.dfly.telemetry.verify_steps,
            .total_spec_proposed = self.dfly.telemetry.proposed_tokens,
            .total_spec_accepted = self.dfly.telemetry.accepted_tokens,
        };
    }

    fn vtModelInfo(ptr: *const anyopaque) backend_mod.ModelInfo {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return .{
            .arch = .hy41,
            .quant_format = .mxfp4,
            .chat_template = .chatml,
            .vocab_size = self.model_cfg.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .eos_token_ids = .{ self.model_cfg.eos_token_id, 0, 0, 0 },
            .eos_token_count = 1,
            .image_token_id = self.model_cfg.image_token_id,
            .supports_vision = false,
            .moe_topk_active = self.model_cfg.num_experts_per_tok,
            .moe_topk_trained = self.model_cfg.num_experts_per_tok,
        };
    }

    fn vtClearRadixCache(_: *anyopaque) void {}

    fn vtFormatProfileJson(ptr: *const anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 {
        const self: *const Hy41Engine = @ptrCast(@alignCast(ptr));
        return try self.snapshotTelemetry().formatJson(allocator);
    }

    const vtable = backend_mod.EngineBackend.VTable{
        .enqueue = vtEnqueue,
        .cancelRequest = vtCancel,
        .step = vtStep,
        .takeDeltas = vtTakeDeltas,
        .hasActiveWork = vtHasActiveWork,
        .snapshotMetrics = vtSnapshotMetrics,
        .modelInfo = vtModelInfo,
        .clearRadixCache = vtClearRadixCache,
        .formatProfileJson = vtFormatProfileJson,
    };
};

// Re-export Engram helper so PR C uses one import.
pub const EngramDiskTable = hy_engram.DiskEngramTable;
