const std = @import("std");
const linux = std.os.linux;
const cfg = @import("../model/inkling2_config.zig").Inkling2Config;

pub const ModelConfig = struct {
    // Text backbone
    vocab_size: u32 = cfg.vocab_size,
    padded_vocab_size: u32 = cfg.padded_vocab_size,
    max_position_embeddings: usize = cfg.max_position_embeddings,
    hidden_size: u32 = cfg.hidden_size,
    num_hidden_layers: u32 = cfg.num_hidden_layers,
    intermediate_size: u32 = cfg.intermediate_size,
    n_routed_experts: u32 = cfg.n_routed_experts,
    num_experts_per_tok: u32 = cfg.num_experts_per_tok,
    num_attention_heads: u32 = cfg.num_attention_heads,
    num_key_value_heads: u32 = cfg.num_key_value_heads,
    head_dim: u32 = cfg.head_dim,
    d_rel: u32 = cfg.d_rel,
    rel_extent: u32 = cfg.rel_extent,
    sliding_window_size: u32 = cfg.sliding_window_size,
    sconv_kernel_size: u32 = cfg.sconv_kernel_size,
    n_layers_per_attn_res_block: u32 = cfg.n_layers_per_attn_res_block,
    local_layer_mask: u64 = defaultLocalLayerMask(),

    // Loop / AttnRes
    loop_start: u32 = cfg.loop_start,
    loop_end: u32 = cfg.loop_end,
    loop_num_passes: u32 = cfg.loop_num_passes,
    loop_gate_rank: u32 = cfg.loop_gate_rank,

    // Scaling & softcaps
    final_logit_softcapping: f32 = cfg.final_logit_softcapping,
    mlp_gate_softcap: f32 = cfg.mlp_gate_softcap,
    mlp_up_softcap: f32 = cfg.mlp_up_softcap,
    rms_norm_eps: f32 = cfg.rms_norm_eps,
    route_scale: f32 = cfg.route_scale,
    qk_l2_clip_threshold: f32 = cfg.qk_l2_clip_threshold,
    rel_l2_clip_threshold: f32 = cfg.rel_l2_clip_threshold,
    log_scaling_alpha: f32 = cfg.log_scaling_alpha,
    log_scaling_n_floor: u32 = cfg.log_scaling_n_floor,

    // MTP / DSpark
    mtp_hidden_size: u32 = cfg.hidden_size,
    mtp_intermediate_size: u32 = 9216,
    mtp_markov_rank: u32 = 256,
    mtp_num_hidden_layers: u32 = 3,
    mtp_block_size: u32 = 8,
    mtp_num_attention_heads: u32 = cfg.num_attention_heads,
    mtp_num_key_value_heads: u32 = cfg.num_key_value_heads,
    mtp_head_dim: u32 = cfg.head_dim,
    mtp_sliding_window_size: u32 = cfg.sliding_window_size,
    mtp_rope_theta: f32 = 1_000_000.0,
    mtp_rms_norm_eps: f32 = cfg.rms_norm_eps,

    // Vision encoder
    vis_hidden_size: u32 = 1024,
    vis_num_hidden_layers: u32 = 23,
    vis_num_attention_heads: u32 = 16,
    vis_projection_hidden_dim: u32 = 4096,
    vis_native_patch_size: u32 = 20,
    vis_adapter_merge_size: u32 = 2,
    vis_posemb_grid_size: u32 = 32,
    vis_layer_norm_eps: f32 = 1.0e-5,

    // Special tokens & sampling defaults
    eos_token_id: ?u32 = null,
    pad_token_id: ?u32 = null,
    bos_token_id: ?u32 = null,
    image_token_id: ?u32 = cfg.image_token_id,
    default_temperature: ?f32 = null,

    pub fn defaultLocalLayerMask() u64 {
        var mask: u64 = 0;
        var l: u32 = 0;
        while (l < cfg.num_hidden_layers) : (l += 1) {
            if (((l + 1) % cfg.n_layers_per_attn_res_block) != 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        return mask;
    }

    pub fn isSlidingLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (layer_idx < 64) {
            return (self.local_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
        }
        return ((layer_idx + 1) % self.n_layers_per_attn_res_block) != 0;
    }

    pub fn isLoopLayer(self: *const ModelConfig, layer_idx: u32) bool {
        return layer_idx >= self.loop_start and layer_idx < self.loop_end;
    }

    pub fn totalVisits(self: *const ModelConfig) u32 {
        const span = self.loop_end -| self.loop_start;
        const extra_passes = self.loop_num_passes -| 1;
        return self.num_hidden_layers + extra_passes * span;
    }

    pub fn swaVisits(self: *const ModelConfig) u32 {
        var swa: u32 = 0;
        var l: u32 = 0;
        while (l < self.num_hidden_layers) : (l += 1) {
            if (self.isSlidingLayer(l)) {
                swa += if (self.isLoopLayer(l)) self.loop_num_passes else 1;
            }
        }
        return swa;
    }

    pub fn fullAttnVisits(self: *const ModelConfig) u32 {
        return self.totalVisits() -| self.swaVisits();
    }

    pub fn validateKernelSupport(self: *const ModelConfig) !void {
        if (self.hidden_size != cfg.hidden_size or
            self.num_hidden_layers != cfg.num_hidden_layers or
            self.n_routed_experts != cfg.n_routed_experts or
            self.intermediate_size != cfg.intermediate_size or
            self.num_attention_heads != cfg.num_attention_heads or
            self.num_key_value_heads != cfg.num_key_value_heads or
            self.head_dim != cfg.head_dim)
        {
            return error.UnsupportedModelDimensions;
        }
    }

    pub fn applyGenerationConfigJson(self: *ModelConfig, allocator: std.mem.Allocator, gen_json_bytes: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, gen_json_bytes, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;
        if (self.eos_token_id == null) {
            if (obj.get("eos_token_id")) |ev| self.eos_token_id = extractFirstTokenId(ev);
        }
        if (self.pad_token_id == null) {
            if (obj.get("pad_token_id")) |pv| self.pad_token_id = extractFirstTokenId(pv);
        }
        if (self.bos_token_id == null) {
            if (obj.get("bos_token_id")) |bv| self.bos_token_id = extractFirstTokenId(bv);
        }
        if (self.default_temperature == null) {
            if (obj.get("temperature")) |tv| self.default_temperature = jsonFloatF32(tv);
        }
    }
};

fn jsonIntU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonIntUsize(val: std.json.Value) ?usize {
    return switch (val) {
        .integer => |i| if (i > 0) @intCast(i) else null,
        else => null,
    };
}

fn jsonFloatF32(val: std.json.Value) ?f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn extractFirstTokenId(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .array => |arr| blk: {
            for (arr.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                    break :blk @intCast(it.integer);
                }
            }
            break :blk null;
        },
        else => null,
    };
}

pub fn parseConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) !ModelConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    const obj = parsed.value.object;

    var is_inkling2 = false;
    if (obj.get("model_type")) |mt| {
        if (mt == .string and std.mem.eql(u8, mt.string, "inkling2_loop")) {
            is_inkling2 = true;
        }
    }
    if (!is_inkling2) {
        if (obj.get("architectures")) |ar| {
            if (ar == .array) {
                for (ar.array.items) |a| {
                    if (a == .string and std.mem.eql(u8, a.string, "Inkling2LoopForConditionalGeneration")) {
                        is_inkling2 = true;
                        break;
                    }
                }
            }
        }
    }
    if (!is_inkling2) return error.UnsupportedModelArchitecture;

    if (obj.get("quantization_config")) |qc| {
        if (qc == .object) {
            if (qc.object.get("quant_method")) |qm| {
                if (qm != .string or !std.mem.eql(u8, qm.string, "hi2")) {
                    return error.UnsupportedQuantMethod;
                }
            }
        }
    }

    var mc: ModelConfig = .{};
    if (obj.get("eos_token_id")) |ev| mc.eos_token_id = extractFirstTokenId(ev);
    if (obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
    if (obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    if (obj.get("image_token_id")) |iv| mc.image_token_id = extractFirstTokenId(iv);

    const text_obj: std.json.ObjectMap = if (obj.get("text_config")) |tc| blk: {
        if (tc == .object) break :blk tc.object;
        break :blk obj;
    } else obj;

    if (text_obj.get("hidden_size")) |v| if (jsonIntU32(v)) |x| { mc.hidden_size = x; };
    if (text_obj.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| { mc.num_hidden_layers = x; };
    if (text_obj.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| { mc.intermediate_size = x; };
    if (text_obj.get("n_routed_experts")) |v| if (jsonIntU32(v)) |x| { mc.n_routed_experts = x; };
    if (text_obj.get("num_experts_per_tok")) |v| if (jsonIntU32(v)) |x| { mc.num_experts_per_tok = x; };
    if (text_obj.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| { mc.num_attention_heads = x; };
    if (text_obj.get("num_key_value_heads")) |v| if (jsonIntU32(v)) |x| { mc.num_key_value_heads = x; };
    if (text_obj.get("head_dim")) |v| if (jsonIntU32(v)) |x| { mc.head_dim = x; };
    if (text_obj.get("d_rel")) |v| if (jsonIntU32(v)) |x| { mc.d_rel = x; };
    if (text_obj.get("rel_extent")) |v| if (jsonIntU32(v)) |x| { mc.rel_extent = x; };
    if (text_obj.get("sliding_window_size")) |v| if (jsonIntU32(v)) |x| { mc.sliding_window_size = x; };
    if (text_obj.get("sconv_kernel_size")) |v| if (jsonIntU32(v)) |x| { mc.sconv_kernel_size = x; };
    if (text_obj.get("n_layers_per_attn_res_block")) |v| if (jsonIntU32(v)) |x| { mc.n_layers_per_attn_res_block = @max(@as(u32, 1), x); };

    if (text_obj.get("vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.padded_vocab_size = x;
        mc.vocab_size = x;
    };
    if (text_obj.get("unpadded_vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vocab_size = x;
    };

    if (text_obj.get("max_position_embeddings")) |v| if (jsonIntUsize(v)) |x| {
        mc.max_position_embeddings = x;
    };
    if (text_obj.get("model_max_length")) |v| if (jsonIntUsize(v)) |x| {
        mc.max_position_embeddings = x;
    };

    if (text_obj.get("local_layer_ids")) |llv| {
        if (llv == .array) {
            var mask: u64 = 0;
            for (llv.array.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer < 64) {
                    mask |= (@as(u64, 1) << @intCast(it.integer));
                }
            }
            mc.local_layer_mask = mask;
        }
    } else {
        var mask: u64 = 0;
        var l: u32 = 0;
        const limit = @min(@as(u32, 64), mc.num_hidden_layers);
        while (l < limit) : (l += 1) {
            if (((l + 1) % mc.n_layers_per_attn_res_block) != 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        mc.local_layer_mask = mask;
    }

    if (text_obj.get("loop_config")) |lc| {
        if (lc == .object) {
            if (lc.object.get("core_start")) |v| if (jsonIntU32(v)) |x| { mc.loop_start = x; };
            if (lc.object.get("core_end")) |v| if (jsonIntU32(v)) |x| { mc.loop_end = x; };
            if (lc.object.get("num_passes")) |v| if (jsonIntU32(v)) |x| { mc.loop_num_passes = x; };
            if (lc.object.get("gate_rank")) |v| if (jsonIntU32(v)) |x| { mc.loop_gate_rank = x; };
        }
    }

    if (text_obj.get("final_logit_softcapping")) |v| if (jsonFloatF32(v)) |x| { mc.final_logit_softcapping = x; };
    if (text_obj.get("mlp_gate_softcap")) |v| if (jsonFloatF32(v)) |x| { mc.mlp_gate_softcap = x; };
    if (text_obj.get("mlp_up_softcap")) |v| if (jsonFloatF32(v)) |x| { mc.mlp_up_softcap = x; };
    if (text_obj.get("rms_norm_eps")) |v| if (jsonFloatF32(v)) |x| { mc.rms_norm_eps = x; };
    if (text_obj.get("route_scale")) |v| if (jsonFloatF32(v)) |x| { mc.route_scale = x; };
    if (text_obj.get("qk_l2_clip_threshold")) |v| if (jsonFloatF32(v)) |x| { mc.qk_l2_clip_threshold = x; };
    if (text_obj.get("rel_l2_clip_threshold")) |v| if (jsonFloatF32(v)) |x| { mc.rel_l2_clip_threshold = x; };
    if (text_obj.get("log_scaling_alpha")) |v| if (jsonFloatF32(v)) |x| { mc.log_scaling_alpha = x; };
    if (text_obj.get("log_scaling_n_floor")) |v| if (jsonIntU32(v)) |x| { mc.log_scaling_n_floor = x; };
    if (mc.eos_token_id == null) {
        if (text_obj.get("eos_token_id")) |ev| mc.eos_token_id = extractFirstTokenId(ev);
    }

    if (obj.get("mtp_config")) |mv| {
        if (mv == .object) {
            const mo = mv.object;
            if (mo.get("hidden_size")) |v| if (jsonIntU32(v)) |x| { mc.mtp_hidden_size = x; };
            if (mo.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| { mc.mtp_intermediate_size = x; };
            if (mo.get("markov_rank")) |v| if (jsonIntU32(v)) |x| { mc.mtp_markov_rank = x; };
            if (mo.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| { mc.mtp_num_hidden_layers = x; };
            if (mo.get("block_size")) |v| if (jsonIntU32(v)) |x| { mc.mtp_block_size = x; };
            if (mo.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| { mc.mtp_num_attention_heads = x; };
            if (mo.get("num_key_value_heads")) |v| if (jsonIntU32(v)) |x| { mc.mtp_num_key_value_heads = x; };
            if (mo.get("head_dim")) |v| if (jsonIntU32(v)) |x| { mc.mtp_head_dim = x; };
            if (mo.get("sliding_window_size")) |v| if (jsonIntU32(v)) |x| { mc.mtp_sliding_window_size = x; };
            if (mo.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| { mc.mtp_rope_theta = x; };
            if (mo.get("rms_norm_eps")) |v| if (jsonFloatF32(v)) |x| { mc.mtp_rms_norm_eps = x; };
        }
    }

    if (obj.get("vision_config")) |vv| {
        if (vv == .object) {
            const vo = vv.object;
            if (vo.get("hidden_size")) |v| if (jsonIntU32(v)) |x| { mc.vis_hidden_size = x; };
            if (vo.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| { mc.vis_num_hidden_layers = x; };
            if (vo.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| { mc.vis_num_attention_heads = x; };
            if (vo.get("projection_hidden_dim")) |v| if (jsonIntU32(v)) |x| { mc.vis_projection_hidden_dim = x; };
            if (vo.get("native_patch_size")) |v| if (jsonIntU32(v)) |x| { mc.vis_native_patch_size = x; };
            if (vo.get("adapter_merge_size")) |v| if (jsonIntU32(v)) |x| { mc.vis_adapter_merge_size = x; };
            if (vo.get("posemb_grid_size")) |v| if (jsonIntU32(v)) |x| { mc.vis_posemb_grid_size = x; };
            if (vo.get("layer_norm_eps")) |v| if (jsonFloatF32(v)) |x| { mc.vis_layer_norm_eps = x; };
        }
    }

    return mc;
}

pub fn readSmallFilePosix(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) !?[]u8 {
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [16384]u8 = undefined;
    while (true) {
        const r = linux.read(fd, &buf, buf.len);
        if (linux.errno(r) != .SUCCESS) return error.ReadFailed;
        if (r == 0) break;
        if (out.items.len + r > max_bytes) return error.FileTooLarge;
        try out.appendSlice(allocator, buf[0..r]);
    }
    return try out.toOwnedSlice(allocator);
}

pub fn loadFromDirPosix(allocator: std.mem.Allocator, dir_path: []const u8) !?ModelConfig {
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(cfg_path);
    const cfg_bytes = (try readSmallFilePosix(allocator, cfg_path, 4 * 1024 * 1024)) orelse return null;
    defer allocator.free(cfg_bytes);

    var mc = try parseConfigJson(allocator, cfg_bytes);

    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{dir_path});
    defer allocator.free(gen_path);
    if (try readSmallFilePosix(allocator, gen_path, 1024 * 1024)) |gen_bytes| {
        defer allocator.free(gen_bytes);
        mc.applyGenerationConfigJson(allocator, gen_bytes);
    }
    return mc;
}

pub fn loadFromDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !?ModelConfig {
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(cfg_path);
    const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024)) catch return null;
    defer allocator.free(cfg_bytes);

    var mc = try parseConfigJson(allocator, cfg_bytes);

    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{dir_path});
    defer allocator.free(gen_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024))) |gen_bytes| {
        defer allocator.free(gen_bytes);
        mc.applyGenerationConfigJson(allocator, gen_bytes);
    } else |_| {}
    return mc;
}

test "parseConfigJson extracts Inkling-2-Mini text, mtp, vision, and generation fields" {
    const sample =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "eos_token_id": 200006,
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {"quant_method": "hi2", "version": "4.1"},
        \\  "mtp_config": {"hidden_size": 2304, "intermediate_size": 9216, "markov_rank": 256, "num_hidden_layers": 3, "block_size": 8, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128},
        \\  "text_config": {
        \\    "hidden_size": 2304,
        \\    "intermediate_size": 1152,
        \\    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        \\    "loop_config": {"core_end": 18, "core_start": 6, "gate_rank": 64, "num_passes": 3},
        \\    "model_max_length": 1048576,
        \\    "n_layers_per_attn_res_block": 6,
        \\    "n_routed_experts": 128,
        \\    "num_attention_heads": 24,
        \\    "num_hidden_layers": 24,
        \\    "num_key_value_heads": 8,
        \\    "head_dim": 128,
        \\    "d_rel": 16,
        \\    "rel_extent": 1024,
        \\    "sliding_window_size": 1024,
        \\    "unpadded_vocab_size": 200058,
        \\    "vocab_size": 201024
        \\  },
        \\  "vision_config": {"hidden_size": 1024, "num_hidden_layers": 23, "num_attention_heads": 16, "projection_hidden_dim": 4096, "native_patch_size": 20, "posemb_grid_size": 32}
        \\}
    ;
    var mc = try parseConfigJson(std.testing.allocator, sample);
    mc.applyGenerationConfigJson(std.testing.allocator, "{\"eos_token_id\":200006,\"pad_token_id\":199999,\"temperature\":1.0}");

    try mc.validateKernelSupport();
    try std.testing.expectEqual(@as(u32, 200_058), mc.vocab_size);
    try std.testing.expectEqual(@as(u32, 201_024), mc.padded_vocab_size);
    try std.testing.expectEqual(@as(usize, 1_048_576), mc.max_position_embeddings);
    try std.testing.expectEqual(@as(u32, 48), mc.totalVisits());
    try std.testing.expectEqual(@as(u32, 40), mc.swaVisits());
    try std.testing.expectEqual(@as(u32, 8), mc.fullAttnVisits());
    try std.testing.expect(mc.isSlidingLayer(0));
    try std.testing.expect(!mc.isSlidingLayer(5));
    try std.testing.expect(!mc.isLoopLayer(5));
    try std.testing.expect(mc.isLoopLayer(6));
    try std.testing.expectEqual(@as(?u32, 200006), mc.eos_token_id);
    try std.testing.expectEqual(@as(?u32, 199999), mc.pad_token_id);
    try std.testing.expectEqual(@as(u32, 256), mc.mtp_markov_rank);
    try std.testing.expectEqual(@as(u32, 23), mc.vis_num_hidden_layers);

    const bad_arch = "{\"architectures\":[\"LlamaForCausalLM\"],\"model_type\":\"llama\"}";
    try std.testing.expectError(error.UnsupportedModelArchitecture, parseConfigJson(std.testing.allocator, bad_arch));

    const bad_quant = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"gptq\"}}";
    try std.testing.expectError(error.UnsupportedQuantMethod, parseConfigJson(std.testing.allocator, bad_quant));
}
