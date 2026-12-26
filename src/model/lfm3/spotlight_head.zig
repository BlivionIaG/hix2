//! Spotlight sidecar head (`spotlight_head.safetensors`) for LFM3-Omni-2B / LFM3-1.7B.
//!
//! Backward-compatible `[6, 16]` wrapper around the shared `src/model/spotlight_head.zig`.
const std = @import("std");
const spotlight_types = @import("../spotlight_types.zig");
const shared = @import("../spotlight_head.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

pub const DEFAULT_N_GLOBAL: usize = C.num_full_attn_layers; // 6
pub const DEFAULT_N_HEADS: usize = C.n_q; // 16
pub const TOTAL_HEADS: usize = DEFAULT_N_GLOBAL * DEFAULT_N_HEADS; // 96

pub const SpotlightHead = shared.SpotlightHeadWithDefaultShape(DEFAULT_N_GLOBAL, DEFAULT_N_HEADS);
pub const formatSiblingSpotlightHeadPath = shared.formatSiblingSpotlightHeadPath;
pub const autoDetectSpotlightHeadPath = shared.autoDetectSpotlightHeadPath;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "SpotlightHead loads safetensors with temps + 2-layer MLP and outputs calibrated probabilities" {
    const a = std.testing.allocator;
    const n_heads = TOTAL_HEADS; // 96
    const mlp_in = 4 * n_heads; // 384
    const mlp_hid = 2;

    var hw: [n_heads]f32 = @splat(0.0);
    hw[0] = 6.0;
    hw[95] = 2.0;

    var ht: [n_heads]f32 = @splat(1.0);
    ht[0] = 0.5; // inv_temp = 2.0

    var w1: [mlp_hid * mlp_in]f32 = @splat(0.0);
    w1[0 * mlp_in + (n_heads + 0)] = 4.0; // reacts to max[0]
    const b1 = [_]f32{ 0.0, -1.0 };
    const w2 = [_]f32{ 2.0, 0.0 };
    const b2 = [_]f32{0.0};
    const lscale = [_]f32{1.0};
    const lbias = [_]f32{-2.5};

    const st_bytes = try shared.appendTestSafetensors(a, &.{
        .{ .name = "head_weights", .shape = &.{ DEFAULT_N_GLOBAL, DEFAULT_N_HEADS }, .vals = &hw },
        .{ .name = "head_temps", .shape = &.{ DEFAULT_N_GLOBAL, DEFAULT_N_HEADS }, .vals = &ht },
        .{ .name = "logit_scale", .shape = &.{1}, .vals = &lscale },
        .{ .name = "logit_bias", .shape = &.{1}, .vals = &lbias },
        .{ .name = "mlp_w1", .shape = &.{ mlp_hid, mlp_in }, .vals = &w1 },
        .{ .name = "mlp_b1", .shape = &.{mlp_hid}, .vals = &b1 },
        .{ .name = "mlp_w2", .shape = &.{ 1, mlp_hid }, .vals = &w2 },
        .{ .name = "mlp_b2", .shape = &.{1}, .vals = &b2 },
    });
    defer a.free(st_bytes);

    var sh = try SpotlightHead.loadFromSlice(a, st_bytes);
    defer sh.deinit();

    try std.testing.expect(sh.has_nonunit_temps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), sh.layerInvTemps(0)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sh.layerInvTemps(5)[15], 1e-6);
    try std.testing.expectEqual(mlp_in, sh.mlp_in_dim);
    try std.testing.expectEqual(mlp_hid, sh.mlp_hidden);

    // 2 lines, 2 tokens (token 0 -> line 0, token 1 -> line 1)
    const ctx_len: usize = 2;
    var per_head: [n_heads * ctx_len]f32 = @splat(0.0);
    per_head[0 * ctx_len + 0] = 0.02; // irrelevant line
    per_head[0 * ctx_len + 1] = 0.80; // relevant line

    const entries = [_]spotlight_types.SpotlightTokenLineEntry{
        .{ .offset = 0, .len = 1 },
        .{ .offset = 1, .len = 1 },
    };
    const weights = [_]spotlight_types.SpotlightTokenLineWeight{
        .{ .line_idx = 0, .weight = 1.0 },
        .{ .line_idx = 1, .weight = 1.0 },
    };

    const res = try sh.scoreTokensAndLines(a, &per_head, ctx_len, 2, &entries, &weights);
    defer a.free(res.token_scores);
    defer a.free(res.line_scores);

    try std.testing.expectEqual(@as(usize, 2), res.line_scores.len);
    try std.testing.expect(res.line_scores[0] >= 0.0 and res.line_scores[0] <= 1.0);
    try std.testing.expect(res.line_scores[1] >= 0.0 and res.line_scores[1] <= 1.0);
    try std.testing.expect(res.line_scores[0] < 0.15);
    try std.testing.expect(res.line_scores[1] > 0.90);
    try std.testing.expect(res.token_scores[1] > res.token_scores[0]);

    // MLP sidecar must explicitly reject >16K contexts on legacy validateContextLimit wrapper.
    try std.testing.expectError(
        error.InvalidSpotlightRequest,
        sh.validateContextLimit(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS + 1, 2),
    );
    try sh.validateContextLimit(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS, 2);

    // Linear-only sidecar calibrates >16K weighted token scores without silent fallback.
    var lin_only = sh;
    lin_only.mlp_hidden = 0;
    try lin_only.validateContextLimit(spotlight_types.MAX_SPOTLIGHT_PER_HEAD_CTX_TOKENS + 1, 2);
    const w_toks = [_]f32{ 0.1, 3.0 };
    const lin_probs = try lin_only.calibrateWeightedLines(a, &w_toks, 2, &entries, &weights);
    defer a.free(lin_probs);
    try std.testing.expect(lin_probs[0] < 0.20 and lin_probs[1] > 0.60);
}
