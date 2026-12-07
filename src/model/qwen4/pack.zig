const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const model_config = @import("../../loader/model_config.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const qwen4_ngram = @import("ngram.zig");
const model_pack = @import("../pack.zig");

const readExactFd = util.common.readExactFd;

fn hashFileSample(h: *std.crypto.hash.sha2.Sha256, fd: linux.fd_t) !u64 {
    const end_rc = linux.lseek(fd, 0, linux.SEEK.END);
    if (linux.errno(end_rc) != .SUCCESS) return error.SeekFailed;
    const fsize: u64 = @intCast(end_rc);
    var sz_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &sz_le, fsize, .little);
    h.update(&sz_le);

    if (linux.errno(linux.lseek(fd, 0, linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
    var buf: [4096]u8 = undefined;
    const head_want: usize = @min(buf.len, @as(usize, @intCast(fsize)));
    if (head_want > 0) {
        try readExactFd(fd, buf[0..head_want]);
        h.update(buf[0..head_want]);
    }
    if (fsize > buf.len) {
        const tail_off: i64 = @intCast(fsize - buf.len);
        if (linux.errno(linux.lseek(fd, tail_off, linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
        try readExactFd(fd, &buf);
        h.update(&buf);
    }
    return fsize;
}

fn computePackSourceId(
    allocator: std.mem.Allocator,
    dir: *const st_dir.SafetensorsDir,
    validate_prod_dims: bool,
    cfg_json_bytes: []const u8,
    gen_json_bytes: ?[]const u8,
) ![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(if (validate_prod_dims) "qwen4v2:prod1:" else "qwen4v2:prod0:");
    h.update(dir.dir_path);
    h.update("\x00");
    h.update(cfg_json_bytes);
    h.update("\x00");
    if (gen_json_bytes) |gb| h.update(gb);
    h.update("\x00");

    var cnt_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &cnt_le, dir.shard_names.items.len, .little);
    h.update(&cnt_le);
    for (dir.shard_names.items) |sname| {
        h.update(sname);
        h.update("\x00");
        const sp = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir.dir_path, sname }, 0);
        defer allocator.free(sp);
        const rc = linux.open(sp.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        _ = try hashFileSample(&h, fd);
    }

    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn checkWriteFileAlreadyOk(allocator: std.mem.Allocator, path: []const u8, expected_src_id: *const [32]u8) ?hix2pack.Hix2PackHeader {
    return model_pack.checkExistingPack(
        allocator,
        path,
        hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_HI2_V5,
        expected_src_id,
    );
}

fn shapeMatches(src: []const usize, exp: []const usize) bool {
    var s_nz: [8]usize = undefined;
    var s_len: usize = 0;
    for (src) |d| {
        if (d != 1) {
            if (s_len >= s_nz.len) return false;
            s_nz[s_len] = d;
            s_len += 1;
        }
    }
    var e_nz: [8]usize = undefined;
    var e_len: usize = 0;
    for (exp) |d| {
        if (d != 1) {
            if (e_len >= e_nz.len) return false;
            e_nz[e_len] = d;
            e_len += 1;
        }
    }
    if (s_len != e_len) return false;
    return std.mem.eql(usize, s_nz[0..s_len], e_nz[0..e_len]);
}

/// Validates and streams a HI2 v5.0 Qwen4 checkpoint directory (`.safetensors` shards +
/// `config.json`) into an aligned, SHA256-verified `.hix2pack` atomically via `.tmp.<pid>.<seq>`.
pub fn packQwen4CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    return packQwen4CheckpointAtomicOpts(allocator, model_dir, out_pack_path, true, out);
}

pub fn packQwen4CheckpointAtomicOpts(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    validate_prod_dims: bool,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var cfgs = try model_pack.loadModelConfigs(allocator, model_dir, true);
    defer cfgs.deinit(allocator);
    const cfg_json_bytes = cfgs.cfg_json.?;
    const gen_json_bytes = cfgs.gen_json;

    var dir = try st_dir.SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    const src_id = try computePackSourceId(allocator, &dir, validate_prod_dims, cfg_json_bytes, gen_json_bytes);
    if (checkWriteFileAlreadyOk(allocator, out_pack_path, &src_id)) |hdr| {
        return hdr;
    }

    for (0..64) |_| {
        const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_pack_path);
        defer allocator.free(tmp_path_z);

        const hdr = packQwen4CheckpointInternal(allocator, &dir, cfg_json_bytes, gen_json_bytes, tmp_path_z, validate_prod_dims, &src_id, out) catch |e| {
            if (e == error.PathAlreadyExists) continue;
            return e;
        };
        errdefer _ = linux.unlink(tmp_path_z.ptr);
        try model_pack.renameTmpOver(allocator, tmp_path_z, out_pack_path);
        return hdr;
    }
    return error.TooManyTmpRetries;
}

pub fn validateQwen4KernelInvariants(mc: *const model_config.ModelConfig) !void {
    if (mc.arch != .qwen4_moe) return error.UnsupportedModelArchitecture;
    if (mc.hidden_size != 2048 or
        mc.hc_count != 4 or
        mc.hc_lowrank != 256 or
        mc.head_dim != 256 or
        mc.linear_conv_kernel_dim != 4 or
        mc.linear_key_head_dim != 128 or
        mc.linear_value_head_dim != 128 or
        mc.indexer_head_dim != 128 or
        mc.indexer_compress_ratio != 4 or
        mc.n_routed_experts == 0 or
        mc.n_routed_experts > 512 or
        (mc.intermediate_size % 128) != 0)
    {
        return error.UnsupportedModelDimensions;
    }
}

fn packQwen4CheckpointInternal(
    allocator: std.mem.Allocator,
    dir_ptr: *st_dir.SafetensorsDir,
    cfg_json_bytes: []const u8,
    gen_json_bytes: ?[]const u8,
    out_pack_path: []const u8,
    validate_prod_dims: bool,
    src_id: *const [32]u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var mc = try model_config.parseConfigJson(allocator, cfg_json_bytes);
    if (gen_json_bytes) |gb| mc.applyGenerationConfigJson(allocator, gb);
    try validateQwen4KernelInvariants(&mc);
    if (validate_prod_dims) {
        try mc.validateKernelSupport();
    }

    const dir = dir_ptr;

    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const vocab_size: usize = @intCast(mc.vocab_size);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(mc.intermediate_size);
    const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);

    const h_k: usize = @intCast(mc.linear_num_key_heads);
    const d_k: usize = @intCast(mc.linear_key_head_dim);
    const h_v: usize = @intCast(mc.linear_num_value_heads);
    const d_v: usize = @intCast(mc.linear_value_head_dim);
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v;
    const vdim: usize = h_v * d_v;

    const h_q: usize = @intCast(mc.num_attention_heads);
    const h_kv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const rot_in: u16 = mc.hi2_rot_in;
    const rot_out: u16 = mc.hi2_rot_out;

    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(allocator, &specs);
    const addPlan = model_pack.pushPlanSpec;

    // 1. Global embeddings & final mHC mixer + lm_head
    // Physical embedding rows (may be padded >= vocab_size); contract stores full physical rows.
    var kbuf: [256]u8 = undefined;
    var nbuf: [256]u8 = undefined;
    const emb_i8_r = try st_dir.getTensorReq(dir, "model.language_model.embed_tokens.hi2v5_row_i8");
    const emb_i8_shp = emb_i8_r.meta.shapeSlice();
    if (emb_i8_shp.len != 2 or emb_i8_shp[0] < vocab_size or emb_i8_shp[1] != H) return error.ShapeMismatch;
    const emb_rows = emb_i8_shp[0];
    try addPlan(allocator, &specs, "embed.row_i8", .i8, &.{ emb_rows, H });
    const emb_sc_r = try st_dir.getTensorReq(dir, "model.language_model.embed_tokens.hi2v5_row_scale");
    if (!shapeMatches(emb_sc_r.meta.shapeSlice(), &.{emb_rows})) return error.ShapeMismatch;
    try addPlan(allocator, &specs, "embed.row_scale", .f16, &.{emb_rows});
    try addPlan(allocator, &specs, "final_hc.norm", .f16, &.{HCH});
    try addPlan(allocator, &specs, "final_hc.down", .f16, &.{ R_hc, HCH });
    try addPlan(allocator, &specs, "final_hc.up", .f16, &.{ HCH, R_hc });
    try addPlan(allocator, &specs, "lm_head.hi2v5blob", .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, "lm_head"))});

    // 2. Per-layer plans
    for (0..num_layers) |l| {
        if (mc.isPleLayer(@intCast(l))) {
            if (mc.ngram_size < 2 or mc.heads_per_ngram == 0) return error.UnsupportedModelDimensions;
            const plan_ng_h: u32 = (mc.ngram_size - 1) * mc.heads_per_ngram;
            if (mc.ple_embed_dim == 0 or (mc.ple_embed_dim % plan_ng_h) != 0) return error.UnsupportedModelDimensions;

            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l}), .f16, &.{ HCH, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l}), .f16, &.{ H, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l}), .f16, &.{HCH});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l}), .f16, &.{ HCH, @intCast(mc.ple_conv_kernel_size) });

            const lm_r = try st_dir.getTensorReq(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{l}));
            const no_r = try st_dir.getTensorReq(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{l}));
            const nv_r = try st_dir.getTensorReq(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{l}));
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}), .i64, lm_r.meta.shapeSlice());
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}), .i64, no_r.meta.shapeSlice());
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}), .i64, nv_r.meta.shapeSlice());

            const n_parts: usize = @intCast(mc.split_ngram_parts);
            for (0..n_parts) |s| {
                const si8 = try st_dir.getTensorReq(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_i8", .{ l, s }));
                const ssc = try st_dir.getTensorReq(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_scale", .{ l, s }));
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }), .i8, si8.meta.shapeSlice());
                try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }), .f16, ssc.meta.shapeSlice());
            }
        }

        // mHC attn & mlp hyper-connections
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l}), .f16, &.{HCH});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}), .f16, &.{ HC, HCH });

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l}), .f16, &.{HCH});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}), .f16, &.{ HC, HCH });

        if (!mc.isFullAttnLayer(@intCast(l))) {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), .f16, &.{ h_v, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), .f16, &.{ h_v, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), .f16, &.{ c_gdn, @intCast(mc.linear_conv_kernel_dim) });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), .f32, &.{h_v});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), .f16, &.{h_v});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l}), .f16, &.{d_v});
        } else {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj", .{l})))});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l}), .f16, &.{D});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l}), .f16, &.{D});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l}), .f16, &.{ (i_h + 1) * i_d, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l}), .f16, &.{i_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l}), .f16, &.{i_d});
            _ = .{ h_q, h_kv, vdim };
        }

        // MoE + Shared expert
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l}), .f16, &.{ n_exp, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l}), .f16, &.{H});
        const w13_b = try hi2_blob.measureStackedHi2V5MergedPartsBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l}), n_exp, 2, inter, @intCast(H));
        const w2_b = try hi2_blob.measureStackedHi2V5MergedPartsBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l}), n_exp, 1, H, @intCast(inter));
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l}), .u8, &.{@intCast(w13_b)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l}), .u8, &.{@intCast(w2_b)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj", .{l})))});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj", .{l})))});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v5blob", .{l}), .u8, &.{@intCast(try hi2_blob.measureSingleHi2V5BlobBytes(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj", .{l})))});
        _ = sh_inter;
    }

    const has_vision = (try dir.getTensor("model.visual.patch_embed.proj.weight")) != null;
    if (has_vision) {
        const vh: usize = @intCast(mc.vis_hidden_size);
        const vmlp: usize = @intCast(mc.vis_intermediate_size);
        const vod: usize = @intCast(mc.vis_out_hidden_size);
        const vpe: usize = @intCast(mc.vis_num_position_embeddings);
        const vp: usize = @intCast(mc.vis_patch_size);
        const vpt: usize = @intCast(mc.vis_temporal_patch_size);
        const vmg: usize = @intCast(mc.vis_spatial_merge_size);
        const vm_in: usize = vh * vmg * vmg;
        const vdepth: usize = @intCast(mc.vis_depth);
        try addPlan(allocator, &specs, "vis.patch_w", .f16, &.{ vh, 3, vpt, vp, vp });
        try addPlan(allocator, &specs, "vis.patch_b", .f16, &.{vh});
        try addPlan(allocator, &specs, "vis.pos_embed", .f16, &.{ vpe, vh });
        try addPlan(allocator, &specs, "vis.merger.ln_w", .f16, &.{vh});
        try addPlan(allocator, &specs, "vis.merger.ln_b", .f16, &.{vh});
        try addPlan(allocator, &specs, "vis.merger.fc1_w", .f16, &.{ vm_in, vm_in });
        try addPlan(allocator, &specs, "vis.merger.fc1_b", .f16, &.{vm_in});
        try addPlan(allocator, &specs, "vis.merger.fc2_w", .f16, &.{ vod, vm_in });
        try addPlan(allocator, &specs, "vis.merger.fc2_b", .f16, &.{vod});
        for (0..vdepth) |vi| {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln1_w", .{vi}), .f16, &.{vh});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln1_b", .{vi}), .f16, &.{vh});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.qkv_w", .{vi}), .f16, &.{ 3 * vh, vh });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.qkv_b", .{vi}), .f16, &.{3 * vh});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.proj_w", .{vi}), .f16, &.{ vh, vh });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.proj_b", .{vi}), .f16, &.{vh});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln2_w", .{vi}), .f16, &.{vh});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln2_b", .{vi}), .f16, &.{vh});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc1_w", .{vi}), .f16, &.{ vmlp, vh });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc1_b", .{vi}), .f16, &.{vmlp});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc2_w", .{vi}), .f16, &.{ vh, vmlp });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc2_b", .{vi}), .f16, &.{vh});
        }
    }

    try addPlan(allocator, &specs, "meta.config_json", .u8, &.{cfg_json_bytes.len});
    try addPlan(allocator, &specs, "meta.source_id", .u8, &.{src_id.len});
    if (gen_json_bytes) |gb| try addPlan(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});

    const plan_items = try model_pack.allocPlanItems(allocator, specs.items);
    defer allocator.free(plan_items);

    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(num_layers),
        .vocab_size = @intCast(vocab_size),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(inter),
        .flags = hix2pack.PACK_FLAG_ARCH_QWEN4 | hix2pack.PACK_FLAG_HI2_V5 | hix2pack.PACK_FLAG_SINGLE_COPY_MOE,
    };

    const out_path_z = try allocator.allocSentinel(u8, out_pack_path.len, 0);
    defer allocator.free(out_path_z);
    @memcpy(out_path_z, out_pack_path);

    var sw = try hix2pack.PackStreamWriter.beginExclusive(allocator, out_pack_path, meta, plan_items);
    // Clean up only the file exclusively created above if streaming fails before finish.
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(out_path_z.ptr);
    };
    defer sw.deinit();

    const writeConv = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sd: *st_dir.SafetensorsDir, src_k: []const u8, dst_k: []const u8, dt: st.DType, expected_shape: []const usize) !void {
            const res = try st_dir.getTensorReq(sd, src_k);
            if (!shapeMatches(res.meta.shapeSlice(), expected_shape)) {
                return error.ShapeMismatch;
            }
            const b = try st_dir.tensorBytesConverted(al, res, dt);
            defer al.free(b);
            try writer.writeNextEntry(dst_k, b);
        }
    }.go;

    const writeSingleV5 = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sd: *st_dir.SafetensorsDir, prefix: []const u8, dst_k: []const u8, ri: u16, ro: u16) !void {
            const blob = try hi2_blob.packSingleHi2V5BlobFromDir(al, sd, prefix, ri, ro);
            defer al.free(blob);
            try writer.writeNextEntry(dst_k, blob);
        }
    }.go;

    try out.print("[pack-qwen4] streaming {d} entries -> {s}\n", .{ specs.items.len, out_pack_path });
    try out.flush();

    try writeConv(allocator, &sw, dir, "model.language_model.embed_tokens.hi2v5_row_i8", "embed.row_i8", .i8, &.{ emb_rows, H });
    try writeConv(allocator, &sw, dir, "model.language_model.embed_tokens.hi2v5_row_scale", "embed.row_scale", .f16, &.{emb_rows});
    try writeConv(allocator, &sw, dir, "model.language_model.hyper_connection_mixer.hc_norm.weight", "final_hc.norm", .f16, &.{HCH});
    try writeConv(allocator, &sw, dir, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "final_hc.down", .f16, &.{ R_hc, HCH });
    try writeConv(allocator, &sw, dir, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "final_hc.up", .f16, &.{ HCH, R_hc });
    try writeSingleV5(allocator, &sw, dir, "lm_head", "lm_head.hi2v5blob", rot_in, rot_out);

    for (0..num_layers) |l| {
        if (mc.isPleLayer(@intCast(l))) {
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l}), .f16, &.{ HCH, H });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l}), .f16, &.{ H, H });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l}), .f16, &.{HCH});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l}), .f16, &.{HCH});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l}), .f16, &.{HCH});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l}), .f16, &.{ HCH, @intCast(mc.ple_conv_kernel_size) });

            if (mc.ngram_size < 2 or mc.heads_per_ngram == 0) return error.UnsupportedModelDimensions;
            const ng_h: usize = @as(usize, @intCast(mc.ngram_size - 1)) * @as(usize, @intCast(mc.heads_per_ngram));
            if (mc.ple_embed_dim == 0 or (mc.ple_embed_dim % @as(u32, @intCast(ng_h))) != 0) return error.UnsupportedModelDimensions;
            const ng_e_hd: usize = @intCast(mc.ple_embed_dim / @as(u32, @intCast(ng_h)));
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}), .i64, &.{@intCast(mc.ngram_size)});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}), .i64, &.{ng_h});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}), .i64, &.{ng_h});

            const n_parts: usize = @intCast(mc.split_ngram_parts);
            for (0..n_parts) |s| {
                const si8_r = try st_dir.getTensorReq(dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_i8", .{ l, s }));
                const sh_rows = si8_r.meta.shapeSlice()[0];
                try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_i8", .{ l, s }), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }), .i8, &.{ sh_rows, ng_e_hd });
                try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_scale", .{ l, s }), try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }), .f16, &.{sh_rows});
            }
        }

        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l}), .f16, &.{HCH});
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l}), .f16, &.{ HC, HCH });

        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l}), .f16, &.{HCH});
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), .f16, &.{ R_hc, HCH });
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), .f16, &.{ HCH, R_hc });
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l}), .f16, &.{ HC, HCH });

        if (!mc.isFullAttnLayer(@intCast(l))) {
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.hi2v5blob", .{l}), rot_in, rot_out);
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.hi2v5blob", .{l}), rot_in, rot_out);
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.hi2v5blob", .{l}), rot_in, rot_out);
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), .f16, &.{ h_v, H });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), .f16, &.{ h_v, H });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), .f16, &.{ c_gdn, @intCast(mc.linear_conv_kernel_dim) });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), .f32, &.{h_v});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), .f16, &.{h_v});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l}), .f16, &.{d_v});
        } else {
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.hi2v5blob", .{l}), rot_in, rot_out);
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v5blob", .{l}), rot_in, rot_out);
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v5blob", .{l}), rot_in, rot_out);
            try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.hi2v5blob", .{l}), rot_in, rot_out);
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l}), .f16, &.{D});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l}), .f16, &.{D});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.indexer.index_qk_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l}), .f16, &.{ (i_h + 1) * i_d, H });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.indexer.q_layernorm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l}), .f16, &.{i_d});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.indexer.k_layernorm.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l}), .f16, &.{i_d});
        }

        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l}), .f16, &.{ n_exp, H });
        try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l}), .f16, &.{H});
        {
            const b13 = try hi2_blob.packStackedHi2V5MergedPartsFromDir(allocator, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l}), n_exp, 2, inter, @intCast(H), rot_in, rot_out);
            defer allocator.free(b13);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l}), b13);
        }
        {
            const b2 = try hi2_blob.packStackedHi2V5MergedPartsFromDir(allocator, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l}), n_exp, 1, H, @intCast(inter), rot_in, rot_out);
            defer allocator.free(b2);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l}), b2);
        }
        try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v5blob", .{l}), rot_in, rot_out);
        try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v5blob", .{l}), rot_in, rot_out);
        try writeSingleV5(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v5blob", .{l}), rot_in, rot_out);
    }

    if (has_vision) {
        const vh: usize = @intCast(mc.vis_hidden_size);
        const vmlp: usize = @intCast(mc.vis_intermediate_size);
        const vod: usize = @intCast(mc.vis_out_hidden_size);
        const vpe: usize = @intCast(mc.vis_num_position_embeddings);
        const vp: usize = @intCast(mc.vis_patch_size);
        const vpt: usize = @intCast(mc.vis_temporal_patch_size);
        const vmg: usize = @intCast(mc.vis_spatial_merge_size);
        const vm_in: usize = vh * vmg * vmg;
        const vdepth: usize = @intCast(mc.vis_depth);
        try writeConv(allocator, &sw, dir, "model.visual.patch_embed.proj.weight", "vis.patch_w", .f16, &.{ vh, 3, vpt, vp, vp });
        try writeConv(allocator, &sw, dir, "model.visual.patch_embed.proj.bias", "vis.patch_b", .f16, &.{vh});
        try writeConv(allocator, &sw, dir, "model.visual.pos_embed.weight", "vis.pos_embed", .f16, &.{ vpe, vh });
        try writeConv(allocator, &sw, dir, "model.visual.merger.norm.weight", "vis.merger.ln_w", .f16, &.{vh});
        try writeConv(allocator, &sw, dir, "model.visual.merger.norm.bias", "vis.merger.ln_b", .f16, &.{vh});
        try writeConv(allocator, &sw, dir, "model.visual.merger.linear_fc1.weight", "vis.merger.fc1_w", .f16, &.{ vm_in, vm_in });
        try writeConv(allocator, &sw, dir, "model.visual.merger.linear_fc1.bias", "vis.merger.fc1_b", .f16, &.{vm_in});
        try writeConv(allocator, &sw, dir, "model.visual.merger.linear_fc2.weight", "vis.merger.fc2_w", .f16, &.{ vod, vm_in });
        try writeConv(allocator, &sw, dir, "model.visual.merger.linear_fc2.bias", "vis.merger.fc2_b", .f16, &.{vod});
        for (0..vdepth) |vi| {
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.norm1.weight", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln1_w", .{vi}), .f16, &.{vh});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.norm1.bias", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln1_b", .{vi}), .f16, &.{vh});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.attn.qkv.weight", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.qkv_w", .{vi}), .f16, &.{ 3 * vh, vh });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.attn.qkv.bias", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.qkv_b", .{vi}), .f16, &.{3 * vh});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.attn.proj.weight", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.proj_w", .{vi}), .f16, &.{ vh, vh });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.attn.proj.bias", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.proj_b", .{vi}), .f16, &.{vh});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.norm2.weight", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln2_w", .{vi}), .f16, &.{vh});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.norm2.bias", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.ln2_b", .{vi}), .f16, &.{vh});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc1_w", .{vi}), .f16, &.{ vmlp, vh });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc1_b", .{vi}), .f16, &.{vmlp});
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc2_w", .{vi}), .f16, &.{ vh, vmlp });
            try writeConv(allocator, &sw, dir, try std.fmt.bufPrint(&kbuf, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{vi}), try std.fmt.bufPrint(&nbuf, "vis.blk.{d}.fc2_b", .{vi}), .f16, &.{vh});
        }
    }

    try sw.writeNextEntry("meta.config_json", cfg_json_bytes);
    try sw.writeNextEntry("meta.source_id", src_id);
    if (gen_json_bytes) |gb| try sw.writeNextEntry("meta.generation_config_json", gb);

    const hdr = try sw.finish();
    finished = true;
    out.print("[PASS] pack_qwen4_checkpoint ({s}): entries={d} payload={d:.2} GiB sha256_ok=true\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    }) catch {};
    out.flush() catch {};
    return hdr;
}
