//! JSON configuration parser and validator for `ACE-Music-V1-Flash` (`§10E`).

const std = @import("std");

pub const Error = error{
    InvalidConfigJson,
    UnsupportedModelArchitecture,
    InvalidAceMusicConfig,
};

pub const AceMusicConfig = struct {
    sample_rate: u32 = 44_100,
    audio_channels: u32 = 2,
    latent_dim: u32 = 64,
    latent_downsample_factor: u32 = 512,
    hidden_size: u32 = 1_024,
    num_hidden_layers: u32 = 24,
    num_attention_heads: u32 = 16,
    head_dim: u32 = 64,
    intermediate_size: u32 = 4_096,
    patch_size: u32 = 2,
    text_embed_dim: u32 = 1_024,
    max_duration_sec: f32 = 240.0,
    guidance_scale: f32 = 3.0,
    num_inference_steps: u32 = 8,
    flow_shift: f32 = 3.0,
    rope_theta: f32 = 10_000.0,
    norm_eps: f32 = 1e-6,
    qk_norm: bool = true,
    mlp_swiglu: bool = true,

    /// Maximum number of latent frames for `max_duration_sec` rounded up to a multiple of `patch_size`.
    pub fn maxLatentFrames(self: *const AceMusicConfig) Error!usize {
        try self.validate();
        return self.latentFramesForDuration(self.max_duration_sec);
    }

    /// Computes latent frame count for `duration_sec`, rounded up to a multiple of `patch_size`.
    pub fn latentFramesForDuration(self: *const AceMusicConfig, duration_sec: f32) Error!usize {
        try self.validate();
        if (!(duration_sec > 0.0) or !std.math.isFinite(duration_sec) or duration_sec > self.max_duration_sec) {
            return Error.InvalidAceMusicConfig;
        }
        const total_samples_f = @as(f64, duration_sec) * @as(f64, @floatFromInt(self.sample_rate));
        const raw_frames_f = @ceil(total_samples_f / @as(f64, @floatFromInt(self.latent_downsample_factor)));
        const raw_frames: usize = @intFromFloat(@max(raw_frames_f, @as(f64, @floatFromInt(self.patch_size))));
        const p: usize = self.patch_size;
        return ((raw_frames + p - 1) / p) * p;
    }

    pub fn numPatches(self: *const AceMusicConfig, latent_frames: usize) Error!usize {
        try self.validate();
        if (latent_frames == 0 or (latent_frames % self.patch_size) != 0) {
            return Error.InvalidAceMusicConfig;
        }
        return latent_frames / self.patch_size;
    }

    pub fn patchDim(self: *const AceMusicConfig) Error!usize {
        try self.validate();
        return std.math.mul(usize, self.latent_dim, self.patch_size) catch Error.InvalidAceMusicConfig;
    }

    pub fn validate(self: *const AceMusicConfig) Error!void {
        if (self.sample_rate < 8_000 or self.sample_rate > 192_000) return Error.InvalidAceMusicConfig;
        if (self.audio_channels == 0 or self.audio_channels > 8) return Error.InvalidAceMusicConfig;
        if (self.latent_dim == 0 or self.latent_downsample_factor == 0) return Error.InvalidAceMusicConfig;
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.num_hidden_layers > 256) {
            return Error.InvalidAceMusicConfig;
        }
        if (self.num_attention_heads == 0 or self.head_dim == 0 or (self.head_dim % 2) != 0) {
            return Error.InvalidAceMusicConfig;
        }
        const expected_hidden = std.math.mul(u32, self.num_attention_heads, self.head_dim) catch {
            return Error.InvalidAceMusicConfig;
        };
        if (self.hidden_size != expected_hidden) return Error.InvalidAceMusicConfig;
        if (self.intermediate_size == 0 or self.patch_size == 0 or self.text_embed_dim == 0) {
            return Error.InvalidAceMusicConfig;
        }
        if (!(self.max_duration_sec > 0.0) or !std.math.isFinite(self.max_duration_sec)) {
            return Error.InvalidAceMusicConfig;
        }
        if (self.guidance_scale < 0.0 or !std.math.isFinite(self.guidance_scale)) {
            return Error.InvalidAceMusicConfig;
        }
        if (self.num_inference_steps == 0) return Error.InvalidAceMusicConfig;
        if (!(self.flow_shift > 0.0) or !std.math.isFinite(self.flow_shift)) return Error.InvalidAceMusicConfig;
        if (!(self.rope_theta > 1.0) or !std.math.isFinite(self.rope_theta)) return Error.InvalidAceMusicConfig;
        if (!(self.norm_eps > 0.0) or !std.math.isFinite(self.norm_eps)) return Error.InvalidAceMusicConfig;
    }

    pub fn parseFromJson(allocator: std.mem.Allocator, json_bytes: []const u8) !AceMusicConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch {
            return Error.InvalidConfigJson;
        };
        defer parsed.deinit();
        if (parsed.value != .object) return Error.InvalidConfigJson;
        const obj = parsed.value.object;

        if (obj.get("model_type")) |mt| {
            if (mt == .string) {
                const ok = std.mem.eql(u8, mt.string, "ace_music_v1_flash") or
                    std.mem.eql(u8, mt.string, "ace_music") or
                    std.mem.eql(u8, mt.string, "ace_step");
                if (!ok) return Error.UnsupportedModelArchitecture;
            }
        }

        var cfg = AceMusicConfig{};
        if (obj.get("sample_rate")) |v| if (jsonU32(v)) |x| {
            cfg.sample_rate = x;
        };
        if (obj.get("audio_channels")) |v| if (jsonU32(v)) |x| {
            cfg.audio_channels = x;
        };
        if (obj.get("latent_dim")) |v| if (jsonU32(v)) |x| {
            cfg.latent_dim = x;
        };
        if (obj.get("latent_downsample_factor")) |v| if (jsonU32(v)) |x| {
            cfg.latent_downsample_factor = x;
        };
        if (obj.get("hidden_size")) |v| if (jsonU32(v)) |x| {
            cfg.hidden_size = x;
        };
        if (obj.get("num_hidden_layers")) |v| if (jsonU32(v)) |x| {
            cfg.num_hidden_layers = x;
        };
        if (obj.get("num_attention_heads")) |v| if (jsonU32(v)) |x| {
            cfg.num_attention_heads = x;
        };
        if (obj.get("head_dim")) |v| if (jsonU32(v)) |x| {
            cfg.head_dim = x;
        };
        if (obj.get("intermediate_size")) |v| if (jsonU32(v)) |x| {
            cfg.intermediate_size = x;
        };
        if (obj.get("patch_size")) |v| if (jsonU32(v)) |x| {
            cfg.patch_size = x;
        };
        if (obj.get("text_embed_dim")) |v| if (jsonU32(v)) |x| {
            cfg.text_embed_dim = x;
        };
        if (obj.get("max_duration_sec")) |v| if (jsonF32(v)) |x| {
            cfg.max_duration_sec = x;
        };
        if (obj.get("guidance_scale")) |v| if (jsonF32(v)) |x| {
            cfg.guidance_scale = x;
        };
        if (obj.get("num_inference_steps")) |v| if (jsonU32(v)) |x| {
            cfg.num_inference_steps = x;
        };
        if (obj.get("flow_shift")) |v| if (jsonF32(v)) |x| {
            cfg.flow_shift = x;
        };
        if (obj.get("rope_theta")) |v| if (jsonF32(v)) |x| {
            cfg.rope_theta = x;
        };
        if (obj.get("norm_eps")) |v| if (jsonF32(v)) |x| {
            cfg.norm_eps = x;
        };
        if (obj.get("qk_norm")) |v| if (v == .bool) {
            cfg.qk_norm = v.bool;
        };
        if (obj.get("mlp_swiglu")) |v| if (v == .bool) {
            cfg.mlp_swiglu = v.bool;
        };

        try cfg.validate();
        return cfg;
    }
};

fn jsonU32(v: std.json.Value) ?u32 {
    return switch (v) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonF32(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

test "AceMusicConfig default and JSON parse validation" {
    const allocator = std.testing.allocator;
    const def = AceMusicConfig{};
    try def.validate();
    try std.testing.expectEqual(@as(usize, 128), try def.patchDim());

    const json =
        \\{
        \\  "model_type": "ace_music_v1_flash",
        \\  "sample_rate": 48000,
        \\  "audio_channels": 2,
        \\  "latent_dim": 32,
        \\  "latent_downsample_factor": 480,
        \\  "hidden_size": 256,
        \\  "num_hidden_layers": 6,
        \\  "num_attention_heads": 8,
        \\  "head_dim": 32,
        \\  "intermediate_size": 512,
        \\  "patch_size": 4,
        \\  "text_embed_dim": 128,
        \\  "max_duration_sec": 30.0,
        \\  "guidance_scale": 2.5,
        \\  "num_inference_steps": 12,
        \\  "flow_shift": 2.0,
        \\  "qk_norm": false
        \\}
    ;
    const cfg = try AceMusicConfig.parseFromJson(allocator, json);
    try std.testing.expectEqual(@as(u32, 48_000), cfg.sample_rate);
    try std.testing.expectEqual(@as(u32, 6), cfg.num_hidden_layers);
    try std.testing.expect(!cfg.qk_norm);
    // 1.0 sec * 48000 / 480 = 100 latent frames, already divisible by patch_size=4.
    const frames = try cfg.latentFramesForDuration(1.0);
    try std.testing.expectEqual(@as(usize, 100), frames);
    try std.testing.expectEqual(@as(usize, 25), try cfg.numPatches(frames));
}

test "AceMusicConfig rejects invalid architecture and parameter combinations" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(
        Error.UnsupportedModelArchitecture,
        AceMusicConfig.parseFromJson(allocator, "{\"model_type\":\"llama\"}"),
    );
    try std.testing.expectError(
        Error.InvalidAceMusicConfig,
        AceMusicConfig.parseFromJson(allocator, "{\"hidden_size\":100,\"num_attention_heads\":8,\"head_dim\":16}"),
    );
    try std.testing.expectError(
        Error.InvalidAceMusicConfig,
        AceMusicConfig.parseFromJson(allocator, "{\"sample_rate\":100}"),
    );
    try std.testing.expectError(
        Error.InvalidAceMusicConfig,
        AceMusicConfig.parseFromJson(allocator, "{\"max_duration_sec\":-1.0}"),
    );
    const cfg = AceMusicConfig{ .max_duration_sec = 10.0 };
    try std.testing.expectError(Error.InvalidAceMusicConfig, cfg.latentFramesForDuration(11.0));
}
