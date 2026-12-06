//! LFM3-Omni-2B text backbone constants (`model.language_model.*`).
//! `ModelConfig.validateKernelSupport` pins hidden/layers/heads/head_dim for `.lfm3_omni`; the layer
//! pattern below is the checkpoint's `layer_types` and is cross-checked against `full_attn_layer_mask`.
const std = @import("std");
const model_config = @import("../../loader/model_config.zig");

pub const LayerKind = enum { conv, full_attn, sliding_attn };

pub const Lfm3Config = struct {
    pub const vocab_size: u32 = 128_000;
    pub const hidden: u32 = 2048;
    pub const layers: u32 = 24;
    pub const inter: u32 = 7680;
    pub const n_q: u32 = 16;
    pub const n_kv: u32 = 4;
    pub const head_dim: u32 = 128;
    pub const conv_k: u32 = 7;
    pub const sliding_window: u32 = 256;
    pub const eps: f32 = 1e-5;
    pub const full_theta: f32 = 1.0e6;
    pub const full_rope_angles: u32 = 32; // partial_rotary_factor 0.5 * head_dim / 2
    pub const sliding_theta: f32 = 1.0e4;
    pub const sliding_rope_angles: u32 = 64;

    pub const kinds: [layers]LayerKind = blk: {
        var k: [layers]LayerKind = undefined;
        for (&k, 0..) |*v, i| {
            v.* = if (i % 2 == 1 or i == 0) .conv else if (i % 4 == 2) .full_attn else .sliding_attn;
        }
        break :blk k;
    };

    pub fn fullAttnMask() u64 {
        var m: u64 = 0;
        for (kinds, 0..) |k, i| if (k == .full_attn) {
            m |= @as(u64, 1) << @intCast(i);
        };
        return m;
    }
};

pub fn checkAgainst(mc: *const model_config.ModelConfig) !void {
    if (mc.arch != .lfm3_omni) return error.WrongArch;
    if (mc.full_attn_layer_mask != Lfm3Config.fullAttnMask()) return error.LayerPatternMismatch;
}

test "layer pattern matches the checkpoint layer_types" {
    // conv conv full conv sliding conv full conv sliding conv full conv sliding conv full conv sliding conv full conv sliding conv full conv
    const expect = std.testing.expectEqual;
    try expect(LayerKind.conv, Lfm3Config.kinds[0]);
    try expect(LayerKind.conv, Lfm3Config.kinds[1]);
    try expect(LayerKind.full_attn, Lfm3Config.kinds[2]);
    try expect(LayerKind.sliding_attn, Lfm3Config.kinds[4]);
    try expect(LayerKind.full_attn, Lfm3Config.kinds[22]);
    try expect(LayerKind.conv, Lfm3Config.kinds[23]);
    var conv: u32 = 0;
    for (Lfm3Config.kinds) |k| {
        if (k == .conv) conv += 1;
    }
    try expect(@as(u32, 13), conv);
}
