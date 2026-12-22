const std = @import("std");

pub const MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS: usize = 16_384;
pub const MAX_SPOTLIGHT_HEADS: usize = 2048;

pub const SpotlightThinking = enum {
    low,
    med,
    high,
    max,
};

pub const SpotlightHeadWeight = struct {
    layer: u32,
    head: u32,
    weight: f32 = 1.0,
};

pub const SpotlightQuerySlice = struct {
    tokens: []const u32,
    probe_start: usize = 0,
    /// Exclusive end index within `tokens` (`0` = `tokens.len`).
    probe_end: usize = 0,

    pub fn resolvedEnd(self: SpotlightQuerySlice) usize {
        return if (self.probe_end == 0) self.tokens.len else self.probe_end;
    }
};

pub const SpotlightRequest = struct {
    /// Shared `(chat_prefix + state + source + items)` tokens prefills once.
    prefix_tokens: []const u32,
    ctx_tok_start: usize,
    ctx_tok_end: usize,
    /// 1..32 query/probe suffixes evaluated against `prefix_tokens`.
    queries: []const SpotlightQuerySlice,
    heads: []const SpotlightHeadWeight = &.{},
    thinking: SpotlightThinking = .high,
    per_head: bool = false,
};

pub const SpotlightHeadScores = struct {
    layer: u32,
    head: u32,
    token_scores: []f32,
};

pub const SpotlightQueryScores = struct {
    /// Aggregated per-context-token scores (len = ctx_tok_end - ctx_tok_start).
    token_scores: []f32,
    /// Optional per-head token scores when `per_head == true`.
    head_scores: []SpotlightHeadScores = &.{},
};

pub const SpotlightResult = struct {
    query_scores: []SpotlightQueryScores,

    pub fn deinit(self: *SpotlightResult, allocator: std.mem.Allocator) void {
        for (self.query_scores) |qs| {
            if (qs.token_scores.len > 0) allocator.free(qs.token_scores);
            for (qs.head_scores) |hs| {
                if (hs.token_scores.len > 0) allocator.free(hs.token_scores);
            }
            if (qs.head_scores.len > 0) allocator.free(qs.head_scores);
        }
        if (self.query_scores.len > 0) allocator.free(self.query_scores);
        self.* = .{ .query_scores = &.{} };
    }
};
