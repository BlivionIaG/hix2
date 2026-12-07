const std = @import("std");
const model_config = @import("../loader/model_config.zig");
const api = @import("../server/openai_anthropic.zig");
const mm = @import("../server/multimodal_decode.zig");

pub const ModelInfo = struct {
    arch: model_config.ModelArch = .inkling2_loop,
    quant_format: model_config.QuantFormat = .hi2_v4_1,
    chat_template: model_config.ChatTemplateKind = .inkling2,
    vocab_size: u32 = 200_058,
    max_seq_len: usize = 1_048_576,
    is_real_weights: bool = false,
    eos_token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_token_count: u8 = 0,
    image_token_id: u32 = 200_054,
    supports_vision: bool = false,
    vision_max_cells: usize = 0,
    vision_max_images: usize = 0,
    has_vcn: bool = false,
};

pub const TokenDelta = struct {
    req_id: u64,
    token_id: u32,
    finished: bool,
    finish_reason: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
};

pub const EngineBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        enqueue: *const fn (
            ptr: *anyopaque,
            prompt_tokens: []const u32,
            images: []mm.DecodedImage,
            sampling: api.SamplingParams,
            eos_token_id: ?u32,
        ) anyerror!u64,
        cancelRequest: *const fn (ptr: *anyopaque, req_id: u64) bool,
        step: *const fn (ptr: *anyopaque) anyerror!bool,
        takeDeltas: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta,
        hasActiveWork: *const fn (ptr: *const anyopaque) bool,
        snapshotMetrics: *const fn (ptr: *const anyopaque) api.EngineMetricsSnapshot,
        modelInfo: *const fn (ptr: *const anyopaque) ModelInfo,
        clearRadixCache: *const fn (ptr: *anyopaque) void,
    };

    pub fn enqueue(
        self: EngineBackend,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        return self.vtable.enqueue(self.ptr, prompt_tokens, images, sampling, eos_token_id);
    }

    pub fn cancelRequest(self: EngineBackend, req_id: u64) bool {
        return self.vtable.cancelRequest(self.ptr, req_id);
    }

    pub fn step(self: EngineBackend) !bool {
        return self.vtable.step(self.ptr);
    }

    pub fn takeDeltas(self: EngineBackend, allocator: std.mem.Allocator) ![]TokenDelta {
        return self.vtable.takeDeltas(self.ptr, allocator);
    }

    pub fn hasActiveWork(self: EngineBackend) bool {
        return self.vtable.hasActiveWork(self.ptr);
    }

    pub fn snapshotMetrics(self: EngineBackend) api.EngineMetricsSnapshot {
        return self.vtable.snapshotMetrics(self.ptr);
    }

    pub fn modelInfo(self: EngineBackend) ModelInfo {
        return self.vtable.modelInfo(self.ptr);
    }

    pub fn clearRadixCache(self: EngineBackend) void {
        self.vtable.clearRadixCache(self.ptr);
    }
};
