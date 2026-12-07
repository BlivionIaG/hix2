const std = @import("std");
const hix2pack = @import("../loader/hix2pack.zig");
const model_config = @import("../loader/model_config.zig");
const inkling2_pack = @import("inkling2/pack.zig");
const qwen4_pack = @import("qwen4/pack.zig");
const lfm3_pack = @import("lfm3/pack.zig");

/// Parses `<model_dir>/config.json` and streams an aligned, SHA256-verified
/// `.hix2pack` atomically via architecture-specific packer dispatch.
pub fn packCheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const cfg_json_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_json_path);
    const cfg_json_bytes = try model_config.readSmallFilePosix(allocator, cfg_json_path, 4 * 1024 * 1024);
    defer if (cfg_json_bytes) |b| allocator.free(b);

    const mc: model_config.ModelConfig = if (cfg_json_bytes) |b| try model_config.parseConfigJson(allocator, b) else .{};
    return switch (mc.arch) {
        .inkling2_loop => inkling2_pack.packInkling2CheckpointAtomic(allocator, model_dir, out_pack_path, out),
        .qwen4_moe => qwen4_pack.packQwen4CheckpointAtomic(allocator, model_dir, out_pack_path, out),
        .lfm3_omni => lfm3_pack.packLfm3CheckpointAtomic(allocator, model_dir, out_pack_path, out),
    };
}
