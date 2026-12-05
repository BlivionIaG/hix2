//! LFM3-Omni-2B checkpoint -> `.hix2pack`.
//!
//! The model is shipped unquantized (BF16). The pack keeps every HF tensor under its original
//! name (the runner indexes by those names, so there is no second key map to maintain) and
//! converts BF16 -> FP16, the gfx1030 compute dtype. F32 tensors (the codec iSTFT window) stay
//! F32. The audio codec lives in `audio_tokenizer/model.safetensors` and is stored in the same
//! pack under the `audio_tokenizer.` prefix.
const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const model_config = @import("../../loader/model_config.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");

pub const CODEC_PREFIX = "audio_tokenizer.";

/// Largest finite FP16 magnitude. A BF16 weight above this would become +/-inf.
const F16_MAX: f32 = 65504.0;

const Source = struct {
    dir: *st_dir.SafetensorsDir,
    prefix: []const u8,
    key: []const u8,
};

fn outDtype(d: st.DType) !st.DType {
    return switch (d) {
        .bf16, .f16 => .f16,
        .f32 => .f32,
        else => error.UnsupportedDType,
    };
}

/// Fails if converting this BF16 tensor to FP16 would overflow (keeps the "never trade quality" rule).
fn checkBf16FitsF16(bytes: []const u8) !void {
    var i: usize = 0;
    while (i + 1 < bytes.len) : (i += 2) {
        const f = util.common.bf16BitsToF32(std.mem.readInt(u16, bytes[i..][0..2], .little));
        if (std.math.isFinite(f) and @abs(f) > F16_MAX) return error.Bf16OutOfFp16Range;
    }
}

fn lessStr(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn collectKeys(allocator: std.mem.Allocator, dir: *st_dir.SafetensorsDir, out: *std.ArrayList([]const u8)) !void {
    var it = dir.key_to_shard.keyIterator();
    while (it.next()) |k| try out.append(allocator, k.*);
    std.mem.sort([]const u8, out.items[out.items.len - dir.key_to_shard.count() ..], {}, lessStr);
}

fn cstr(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const z = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(z, s);
    return z;
}

fn fileExists(allocator: std.mem.Allocator, path: []const u8) bool {
    const z = cstr(allocator, path) catch return false;
    defer allocator.free(z);
    return linux.errno(linux.access(z.ptr, 0)) == .SUCCESS;
}

pub fn packLfm3CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cfg_path = try std.fmt.allocPrint(arena, "{s}/config.json", .{model_dir});
    const cfg_bytes = (try model_config.readSmallFilePosix(arena, cfg_path, 4 * 1024 * 1024)) orelse return error.MissingConfigJson;
    const gen_path = try std.fmt.allocPrint(arena, "{s}/generation_config.json", .{model_dir});
    const gen_bytes = try model_config.readSmallFilePosix(arena, gen_path, 1024 * 1024);

    const mc = try model_config.parseConfigJson(arena, cfg_bytes);
    if (mc.arch != .lfm3_omni) return error.UnsupportedModelArchitecture;
    try mc.validateKernelSupport();

    var main_dir = try st_dir.SafetensorsDir.open(arena, model_dir);
    defer main_dir.deinit();
    const codec_dir_path = try std.fmt.allocPrint(arena, "{s}/audio_tokenizer", .{model_dir});
    const codec_file = try std.fmt.allocPrint(arena, "{s}/model.safetensors", .{codec_dir_path});
    var codec_dir: ?st_dir.SafetensorsDir = null;
    if (fileExists(arena, codec_file)) codec_dir = try st_dir.SafetensorsDir.open(arena, codec_dir_path);
    defer if (codec_dir) |*d| d.deinit();

    // Deterministic order: main tensors by name, then codec tensors by name.
    var sources = std.ArrayList(Source).empty;
    var keys = std.ArrayList([]const u8).empty;
    try collectKeys(arena, &main_dir, &keys);
    for (keys.items) |k| try sources.append(arena, .{ .dir = &main_dir, .prefix = "", .key = k });
    if (codec_dir) |*cd| {
        var ckeys = std.ArrayList([]const u8).empty;
        try collectKeys(arena, cd, &ckeys);
        for (ckeys.items) |k| try sources.append(arena, .{ .dir = cd, .prefix = CODEC_PREFIX, .key = k });
    }

    // Plan + source id (config, then every tensor name/dtype/shape).
    var id_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    id_hasher.update("lfm3v1:");
    id_hasher.update(cfg_bytes);

    var plan = std.ArrayList(hix2pack.PackPlanItem).empty;
    var pack_names = std.ArrayList([]const u8).empty;
    for (sources.items) |src| {
        const res = (try src.dir.getTensor(src.key)) orelse return error.MissingTensor;
        const dt = try outDtype(res.meta.dtype);
        const shape = try arena.dupe(usize, res.meta.shapeSlice());
        const name = try std.fmt.allocPrint(arena, "{s}{s}", .{ src.prefix, src.key });
        try pack_names.append(arena, name);
        try plan.append(arena, .{ .name = name, .dtype = dt, .shape = shape, .byte_len = res.meta.numel() * dt.byteSize() });
        id_hasher.update(name);
        id_hasher.update(&.{@as(u8, @intFromEnum(res.meta.dtype))});
        for (shape) |d| id_hasher.update(std.mem.asBytes(&@as(u64, d)));
    }
    var src_id: [32]u8 = undefined;
    id_hasher.final(&src_id);

    try plan.append(arena, .{ .name = "meta.config_json", .dtype = .u8, .shape = &.{cfg_bytes.len}, .byte_len = cfg_bytes.len });
    if (gen_bytes) |g| try plan.append(arena, .{ .name = "meta.generation_config_json", .dtype = .u8, .shape = &.{g.len}, .byte_len = g.len });
    try plan.append(arena, .{ .name = "meta.source_id", .dtype = .u8, .shape = &.{src_id.len}, .byte_len = src_id.len });

    const meta = hix2pack.ModelMeta{
        .hidden_size = mc.hidden_size,
        .num_layers = mc.num_hidden_layers,
        .vocab_size = mc.vocab_size,
        .n_experts = 0,
        .intermediate_size = mc.intermediate_size,
        .flags = hix2pack.PACK_FLAG_ARCH_LFM3,
    };

    const tmp_path = try std.fmt.allocPrint(arena, "{s}.tmp.{d}", .{ out_pack_path, linux.getpid() });
    const tmp_z = try cstr(arena, tmp_path);
    const out_z = try cstr(arena, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(arena, tmp_path, meta, plan.items);
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(tmp_z.ptr);
    };
    defer sw.deinit();

    try out.print("[pack-lfm3] {d} tensors -> {s}\n", .{ sources.items.len, out_pack_path });
    try out.flush();

    for (sources.items, pack_names.items) |src, name| {
        const res = (try src.dir.getTensor(src.key)) orelse return error.MissingTensor;
        if (res.meta.dtype == .bf16) try checkBf16FitsF16(res.bytes);
        const want = try outDtype(res.meta.dtype);
        const buf = try st_dir.tensorBytesConverted(allocator, res, want);
        defer allocator.free(buf);
        try sw.writeNextEntry(name, buf);
    }
    try sw.writeNextEntry("meta.config_json", cfg_bytes);
    if (gen_bytes) |g| try sw.writeNextEntry("meta.generation_config_json", g);
    try sw.writeNextEntry("meta.source_id", &src_id);

    const hdr = try sw.finish();
    finished = true;
    if (linux.errno(linux.rename(tmp_z.ptr, out_z.ptr)) != .SUCCESS) return error.RenameFailed;
    try out.print("[PASS] pack_lfm3_checkpoint ({s}): entries={d} payload={d:.2} GiB\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    try out.flush();
    return hdr;
}

test "checkBf16FitsF16 rejects values that overflow fp16" {
    // bf16 0x4780 = 65536.0 (> 65504), bf16 0x3f80 = 1.0
    var ok = [_]u8{ 0x80, 0x3f };
    try checkBf16FitsF16(&ok);
    var bad = [_]u8{ 0x80, 0x47 };
    try std.testing.expectError(error.Bf16OutOfFp16Range, checkBf16FitsF16(&bad));
}
