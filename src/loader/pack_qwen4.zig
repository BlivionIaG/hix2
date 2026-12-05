const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const st = @import("safetensors.zig");
const model_config = @import("model_config.zig");
const hix2pack = @import("hix2pack.zig");
const st_dir = @import("safetensors_dir.zig");
const hi2_blob = @import("hi2_blob.zig");
const hi2_v5 = @import("hi2_v5.zig");
const qwen4_ngram = @import("../model/qwen4/ngram.zig");

var tmp_seq_counter: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

pub fn createPrivateTmpDir(allocator: std.mem.Allocator, prefix: []const u8) ![]u8 {
    const pid: u32 = @intCast(linux.getpid());
    for (0..256) |_| {
        const seq = tmp_seq_counter.fetchAdd(1, .monotonic);
        const dir_z = try std.fmt.allocPrintSentinel(allocator, "{s}_{d}_{d}", .{ prefix, pid, seq }, 0);
        const rc = linux.mkdir(dir_z.ptr, 0o700);
        const err = linux.errno(rc);
        if (err == .SUCCESS) {
            // Return non-sentinel slice sharing same buffer length? Allocate owned slice without sentinel.
            const out_dir = allocator.dupe(u8, dir_z) catch |e| {
                _ = linux.rmdir(dir_z.ptr);
                allocator.free(dir_z);
                return e;
            };
            allocator.free(dir_z);
            return out_dir;
        }
        allocator.free(dir_z);
        if (err != .EXIST) return error.MkdirFailed;
    }
    return error.TooManyTmpRetries;
}

fn readExactFd(fd: linux.fd_t, dst: []u8) !void {
    var got: usize = 0;
    while (got < dst.len) {
        const rc = linux.read(fd, dst[got..].ptr, dst.len - got);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return error.ReadFailed;
        if (rc == 0) return error.UnexpectedEof;
        got += rc;
    }
}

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
    var pf = hix2pack.Hix2PackStream.open(allocator, path, false, true) catch return null;
    defer pf.deinit();
    if ((pf.header.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) == 0 or
        (pf.header.meta.flags & hix2pack.PACK_FLAG_HI2_V5) == 0)
    {
        return null;
    }
    const got_id = pf.readEntryOptAlloc(allocator, "meta.source_id") catch return null;
    defer if (got_id) |b| allocator.free(b);
    const id_bytes = got_id orelse return null;
    if (!std.mem.eql(u8, id_bytes, expected_src_id)) return null;
    return pf.header;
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
    const cfg_json_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_json_path);
    const cfg_json_bytes = (try model_config.readSmallFilePosix(allocator, cfg_json_path, 4 * 1024 * 1024)) orelse return error.MissingConfigJson;
    defer allocator.free(cfg_json_bytes);

    const gen_json_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_json_path);
    const gen_json_bytes = try model_config.readSmallFilePosix(allocator, gen_json_path, 1024 * 1024);
    defer if (gen_json_bytes) |b| allocator.free(b);

    var dir = try st_dir.SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    const src_id = try computePackSourceId(allocator, &dir, validate_prod_dims, cfg_json_bytes, gen_json_bytes);
    if (checkWriteFileAlreadyOk(allocator, out_pack_path, &src_id)) |hdr| {
        return hdr;
    }

    const out_path_z = try allocator.allocSentinel(u8, out_pack_path.len, 0);
    defer allocator.free(out_path_z);
    @memcpy(out_path_z, out_pack_path);

    const pid: u32 = @intCast(linux.getpid());
    for (0..64) |_| {
        const seq = tmp_seq_counter.fetchAdd(1, .monotonic);
        const tmp_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}.{d}", .{ out_pack_path, pid, seq }, 0);
        defer allocator.free(tmp_path_z);

        const hdr = packQwen4CheckpointInternal(allocator, &dir, cfg_json_bytes, gen_json_bytes, tmp_path_z, validate_prod_dims, &src_id, out) catch |e| {
            if (e == error.PathAlreadyExists) continue;
            return e;
        };
        errdefer _ = linux.unlink(tmp_path_z.ptr);
        const rrc = linux.rename(tmp_path_z.ptr, out_path_z.ptr);
        if (linux.errno(rrc) != .SUCCESS) return error.RenameFailed;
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

pub fn packQwen4Checkpoint(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    validate_prod_dims: bool,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const cfg_json_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_json_path);
    const cfg_json_bytes = (try model_config.readSmallFilePosix(allocator, cfg_json_path, 4 * 1024 * 1024)) orelse return error.MissingConfigJson;
    defer allocator.free(cfg_json_bytes);

    const gen_json_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_json_path);
    const gen_json_bytes = try model_config.readSmallFilePosix(allocator, gen_json_path, 1024 * 1024);
    defer if (gen_json_bytes) |b| allocator.free(b);

    var dir = try st_dir.SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    const src_id = try computePackSourceId(allocator, &dir, validate_prod_dims, cfg_json_bytes, gen_json_bytes);
    return packQwen4CheckpointInternal(allocator, &dir, cfg_json_bytes, gen_json_bytes, out_pack_path, validate_prod_dims, &src_id, out);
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

    const PlanSpec = struct {
        name: []u8,
        dtype: st.DType,
        shape: [4]usize,
        ndim: u8,
        byte_len: u64,
    };
    var specs = std.ArrayList(PlanSpec).empty;
    defer {
        for (specs.items) |sp| allocator.free(sp.name);
        specs.deinit(allocator);
    }

    const addPlan = struct {
        fn push(al: std.mem.Allocator, list: *std.ArrayList(PlanSpec), name: []const u8, dt: st.DType, shp: []const usize) !void {
            var el: u64 = 1;
            var s_arr: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| {
                el *= @intCast(d);
                s_arr[i] = d;
            }
            const eb: u64 = switch (dt) {
                .f16 => 2,
                .f32 => 4,
                .i8, .u8 => 1,
                .u32 => 4,
                .i64 => 8,
                else => return error.UnsupportedDType,
            };
            try list.append(al, .{
                .name = try al.dupe(u8, name),
                .dtype = dt,
                .shape = s_arr,
                .ndim = @intCast(shp.len),
                .byte_len = el * eb,
            });
        }
    }.push;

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

    try addPlan(allocator, &specs, "meta.config_json", .u8, &.{cfg_json_bytes.len});
    try addPlan(allocator, &specs, "meta.source_id", .u8, &.{src_id.len});
    if (gen_json_bytes) |gb| try addPlan(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});

    var plan_items = try allocator.alloc(hix2pack.PackPlanItem, specs.items.len);
    defer allocator.free(plan_items);
    for (specs.items, 0..) |*sp, i| {
        plan_items[i] = .{
            .name = sp.name,
            .dtype = sp.dtype,
            .shape = sp.shape[0..sp.ndim],
            .byte_len = sp.byte_len,
        };
    }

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

// ---------------------------------------------------------------------------
// Synthetic 4-layer HI2 v5.0 Qwen4 checkpoint builder (shared by unit test + E2E)
// ---------------------------------------------------------------------------
pub const SynthTensorSpec = struct {
    name: []u8,
    dtype_str: []const u8,
    shape: [4]usize,
    ndim: u8,
    data: []u8,
};

pub fn xs32(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

pub fn writeSyntheticQwen4V5Safetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
) !void {
    const H: usize = 2048;
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const R_hc: usize = 256;
    const n_layers: usize = 4;
    const h_k: usize = 16;
    const d_k: usize = 128;
    const h_v: usize = 32;
    const d_v: usize = 128;
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v; // 8192
    const vdim: usize = h_v * d_v; // 4096
    const h_q: usize = 16;
    const h_kv: usize = 2;
    const D: usize = 256;
    const i_h: usize = 4;
    const i_d: usize = 128;

    const cfg_json = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {{"quant_method": "hi2", "format_version": 5, "rot_in": 128, "rot_out": 1}},
        \\  "text_config": {{
        \\    "hidden_size": {d},
        \\    "num_hidden_layers": {d},
        \\    "num_attention_heads": {d},
        \\    "num_key_value_heads": {d},
        \\    "head_dim": {d},
        \\    "num_experts": {d},
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": {d},
        \\    "shared_expert_intermediate_size": {d},
        \\    "hc_count": {d},
        \\    "hc_lowrank": {d},
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": {d},
        \\    "linear_num_key_heads": {d},
        \\    "linear_num_value_heads": {d},
        \\    "linear_value_head_dim": {d},
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": {d},
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": {d},
        \\    "ple_embed_dim": {d},
        \\    "ple_conv_kernel_size": 4,
        \\    "ple_layer_ids": [2],
        \\    "ngram_size": 3,
        \\    "ngram_vocab_size_base": 64,
        \\    "heads_per_ngram": 8,
        \\    "split_ngram_parts": {d},
        \\    "make_ngram_vocab_size_divisible_by": 16,
        \\    "output_gate_type": "sigmoid",
        \\    "vocab_size": {d},
        \\    "max_position_embeddings": 4096,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "full_attention_interval": 4,
        \\    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\    "rope_parameters": {{"rope_theta": 10000000, "partial_rotary_factor": 0.25}}
        \\  }}
        \\}}
    , .{ H, n_layers, h_q, h_kv, D, n_exp, inter, inter, HC, R_hc, d_k, h_k, h_v, d_v, i_d, i_h, H, ngram_parts, vocab });
    defer allocator.free(cfg_json);

    {
        const cp = try std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{dir_path}, 0);
        defer allocator.free(cp);
        const fd_rc = linux.open(cp.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o600);
        if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(fd_rc);
        defer _ = linux.close(fd);
        try util.common.writeAllFd(fd, cfg_json);
    }

    var specs = std.ArrayList(SynthTensorSpec).empty;
    defer {
        for (specs.items) |sp| {
            allocator.free(sp.name);
            allocator.free(sp.data);
        }
        specs.deinit(allocator);
    }

    const pushF16 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), name: []const u8, shp: []const usize, seed: u32, bias: f64, scale: f64) !void {
            var nel: usize = 1;
            var sa: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| {
                nel *= d;
                sa[i] = d;
            }
            const raw = try al.alloc(u8, nel * 2);
            errdefer al.free(raw);
            const u16s: []u16 = @ptrCast(@alignCast(raw));
            var s = seed;
            for (u16s) |*v| {
                const r = @as(i32, @intCast(xs32(&s) % 101)) - 50;
                v.* = @bitCast(@as(f16, @floatCast(bias + @as(f64, @floatFromInt(r)) * scale)));
            }
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype_str = "F16", .shape = sa, .ndim = @intCast(shp.len), .data = raw });
        }
    }.go;

    const pushF32 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), name: []const u8, shp: []const usize, val_base: f32) !void {
            var nel: usize = 1;
            var sa: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| {
                nel *= d;
                sa[i] = d;
            }
            const raw = try al.alloc(u8, nel * 4);
            errdefer al.free(raw);
            for (0..nel) |i| {
                const v: f32 = val_base + 0.01 * @as(f32, @floatFromInt(i % 7));
                std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(v), .little);
            }
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype_str = "F32", .shape = sa, .ndim = @intCast(shp.len), .data = raw });
        }
    }.go;

    const pushSingleV5 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), pref: []const u8, r: usize, k: usize, nbits: u8, with_cs: bool, seed: u32) !void {
            const g_r = (r + 63) / 64;
            const wr: usize = (k * nbits) / 32;
            const codes_b = try al.alloc(u8, r * wr * 4);
            const bo_b = try al.alloc(u8, (g_r + 1) * 4);
            const bnb_b = try al.alloc(u8, g_r);
            const rs_b = try al.alloc(u8, r * 4);
            errdefer {
                al.free(codes_b);
                al.free(bo_b);
                al.free(bnb_b);
                al.free(rs_b);
            }

            for (0..g_r) |g| {
                const br = @min(64, r - g * 64);
                const woff: i32 = if (g == 0) 0 else std.mem.readInt(i32, bo_b[(g - 1) * 4 ..][0..4], .little) + @as(i32, @intCast(@min(64, r - (g - 1) * 64) * wr));
                std.mem.writeInt(i32, bo_b[g * 4 ..][0..4], woff, .little);
                bnb_b[g] = nbits;
                _ = br;
            }
            const br_l = @min(64, r - (g_r - 1) * 64);
            std.mem.writeInt(i32, bo_b[g_r * 4 ..][0..4], std.mem.readInt(i32, bo_b[(g_r - 1) * 4 ..][0..4], .little) + @as(i32, @intCast(br_l * wr)), .little);

            const qv = try al.alloc(u8, k);
            defer al.free(qv);
            const row_w = try al.alloc(u32, wr);
            defer al.free(row_w);
            var s = seed;
            const mod_q: u32 = if (nbits == 8) 127 else (@as(u32, 1) << @intCast(nbits));
            for (0..r) |ri| {
                const rsf: f32 = @floatCast((0.0004 + 0.0001 * @as(f64, @floatFromInt(ri % 7))) * @as(f64, if ((ri & 1) == 0) 1.0 else -1.0));
                std.mem.writeInt(u32, rs_b[ri * 4 ..][0..4], @bitCast(rsf), .little);
                for (0..k) |ci| {
                    if (nbits == 8) {
                        const sv: i8 = @intCast(@as(i32, @intCast(xs32(&s) % (2 * mod_q - 1))) - @as(i32, @intCast(mod_q - 1)));
                        qv[ci] = @bitCast(sv);
                    } else {
                        qv[ci] = @intCast(xs32(&s) % mod_q);
                    }
                }
                try hi2_v5.packCodesV5(qv, nbits, row_w);
                @memcpy(codes_b[ri * wr * 4 ..][0 .. wr * 4], std.mem.sliceAsBytes(row_w));
            }

            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_codes", .{pref}), .dtype_str = "I32", .shape = .{ r * wr, 0, 0, 0 }, .ndim = 1, .data = codes_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_off", .{pref}), .dtype_str = "I32", .shape = .{ g_r + 1, 0, 0, 0 }, .ndim = 1, .data = bo_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_nbits", .{pref}), .dtype_str = "U8", .shape = .{ g_r, 0, 0, 0 }, .ndim = 1, .data = bnb_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_row_scale", .{pref}), .dtype_str = "F32", .shape = .{ r, 0, 0, 0 }, .ndim = 1, .data = rs_b });

            if (with_cs) {
                const cs_b = try al.alloc(u8, k * 2);
                const cs16: []u16 = @ptrCast(@alignCast(cs_b));
                for (cs16, 0..) |*v, ci| v.* = @bitCast(@as(f16, @floatCast(0.9 + 0.02 * @as(f64, @floatFromInt(ci % 5)))));
                try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_col_scale", .{pref}), .dtype_str = "F16", .shape = .{ k, 0, 0, 0 }, .ndim = 1, .data = cs_b });
            }
        }
    }.go;

    const pushStackedV5 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), pref: []const u8, ne: usize, np: usize, r_exp: usize, k: usize, with_cs: bool, seed: u32) !void {
            const tot_r = ne * r_exp;
            const g_tot = tot_r / 64;
            const wr: usize = (k * 4) / 32;
            const codes_b = try al.alloc(u8, tot_r * wr * 4);
            const bo_b = try al.alloc(u8, (g_tot + 1) * 4);
            const bnb_b = try al.alloc(u8, g_tot);
            const rs_b = try al.alloc(u8, tot_r * 4);
            const po_b = try al.alloc(u8, (ne * np + 1) * 4);

            for (0..g_tot + 1) |g| std.mem.writeInt(i32, bo_b[g * 4 ..][0..4], @intCast(g * 64 * wr), .little);
            @memset(bnb_b, 4);
            const part_r = r_exp / np;
            for (0..ne * np + 1) |pi| std.mem.writeInt(i32, po_b[pi * 4 ..][0..4], @intCast(pi * part_r), .little);

            const qv = try al.alloc(u8, k);
            defer al.free(qv);
            const row_w = try al.alloc(u32, wr);
            defer al.free(row_w);
            var s = seed;
            for (0..tot_r) |ri| {
                const rsf: f32 = @floatCast((0.0005 + 0.0001 * @as(f64, @floatFromInt(ri % 9))) * @as(f64, if ((ri % 3) == 0) -1.0 else 1.0));
                std.mem.writeInt(u32, rs_b[ri * 4 ..][0..4], @bitCast(rsf), .little);
                for (0..k) |ci| qv[ci] = @intCast(xs32(&s) % 16);
                try hi2_v5.packCodesV5(qv, 4, row_w);
                @memcpy(codes_b[ri * wr * 4 ..][0 .. wr * 4], std.mem.sliceAsBytes(row_w));
            }

            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_codes", .{pref}), .dtype_str = "I32", .shape = .{ tot_r * wr, 0, 0, 0 }, .ndim = 1, .data = codes_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_off", .{pref}), .dtype_str = "I32", .shape = .{ g_tot + 1, 0, 0, 0 }, .ndim = 1, .data = bo_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_nbits", .{pref}), .dtype_str = "U8", .shape = .{ g_tot, 0, 0, 0 }, .ndim = 1, .data = bnb_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_row_scale", .{pref}), .dtype_str = "F32", .shape = .{ tot_r, 0, 0, 0 }, .ndim = 1, .data = rs_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_part_off", .{pref}), .dtype_str = "I32", .shape = .{ ne * np + 1, 0, 0, 0 }, .ndim = 1, .data = po_b });
            if (with_cs) {
                const cs_b = try al.alloc(u8, ne * k * 2);
                const cs16: []u16 = @ptrCast(@alignCast(cs_b));
                for (cs16, 0..) |*v, ci| v.* = @bitCast(@as(f16, @floatCast(0.85 + 0.03 * @as(f64, @floatFromInt(ci % 5)))));
                try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_col_scale", .{pref}), .dtype_str = "F16", .shape = .{ ne, k, 0, 0 }, .ndim = 2, .data = cs_b });
            }
        }
    }.go;

    // Global embed_tokens int8row + final HC + lm_head plain8
    {
        const ei8 = try allocator.alloc(u8, vocab * H);
        const esc = try allocator.alloc(u8, vocab * 2);
        var s: u32 = 0x9001;
        for (0..vocab) |v| {
            const sc: f16 = @floatCast(0.008 + 0.0005 * @as(f64, @floatFromInt(v % 5)));
            std.mem.writeInt(u16, esc[v * 2 ..][0..2], @bitCast(sc), .little);
            for (0..H) |ci| {
                const qv: i8 = @intCast(@as(i32, @intCast(xs32(&s) % 41)) - 20);
                ei8[v * H + ci] = @bitCast(qv);
            }
        }
        try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.embed_tokens.hi2v5_row_i8"), .dtype_str = "I8", .shape = .{ vocab, H, 0, 0 }, .ndim = 2, .data = ei8 });
        try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.embed_tokens.hi2v5_row_scale"), .dtype_str = "F16", .shape = .{ vocab, 0, 0, 0 }, .ndim = 1, .data = esc });
    }
    try pushF16(allocator, &specs, "model.language_model.hyper_connection_mixer.hc_norm.weight", &.{HCH}, 0x9002, 0.0, 0.002);
    try pushF16(allocator, &specs, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ R_hc, HCH }, 0x9003, 0.0, 0.001);
    try pushF16(allocator, &specs, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ HCH, R_hc }, 0x9004, 0.0, 0.002);
    try pushSingleV5(allocator, &specs, "lm_head", vocab, H, 8, false, 0x9005);

    var nbuf: [256]u8 = undefined;
    for (0..n_layers) |l| {
        if (l == 1) {
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.key_proj.weight", &.{ HCH, H }, 0x9101, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.value_proj.weight", &.{ H, H }, 0x9102, 0.0, 0.004);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.norm_key.weight", &.{HCH}, 0x9103, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.norm_query.weight", &.{HCH}, 0x9104, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.norm_conv.weight", &.{HCH}, 0x9105, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.conv1d.weight", &.{ HCH, 1, 4 }, 0x9106, 0.0, 0.01);

            const mults = try qwen4_ngram.computeLayerMultipliers(allocator, 3, @intCast(vocab), 4242, 0);
            defer allocator.free(mults);
            const sizes = try qwen4_ngram.computeNgramVocabSizes(allocator, 16, 64, 0);
            defer allocator.free(sizes);
            const offs = try qwen4_ngram.computeNgramOffsets(allocator, sizes);
            defer allocator.free(offs.offsets);

            const m_b = try allocator.alloc(u8, mults.len * 8);
            @memcpy(m_b, std.mem.sliceAsBytes(mults));
            try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"), .dtype_str = "I64", .shape = .{ mults.len, 0, 0, 0 }, .ndim = 1, .data = m_b });
            const o_b = try allocator.alloc(u8, offs.offsets.len * 8);
            @memcpy(o_b, std.mem.sliceAsBytes(offs.offsets));
            try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"), .dtype_str = "I64", .shape = .{ offs.offsets.len, 0, 0, 0 }, .ndim = 1, .data = o_b });
            const v_b = try allocator.alloc(u8, sizes.len * 8);
            @memcpy(v_b, std.mem.sliceAsBytes(sizes));
            try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"), .dtype_str = "I64", .shape = .{ sizes.len, 0, 0, 0 }, .ndim = 1, .data = v_b });

            const tspec = qwen4_ngram.computeTableSpec(sizes, @intCast(ngram_parts), 16, 128);
            const sh_rows: usize = @intCast(tspec.shard_rows);
            for (0..ngram_parts) |sh| {
                const row_i8 = try allocator.alloc(u8, sh_rows * i_d);
                const row_sc = try allocator.alloc(u8, sh_rows * 2);
                var s_ng: u32 = @intCast(0x9200 + sh);
                for (0..sh_rows) |rr| {
                    std.mem.writeInt(u16, row_sc[rr * 2 ..][0..2], @bitCast(@as(f16, 0.01)), .little);
                    for (0..i_d) |d_i| row_i8[rr * i_d + d_i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(xs32(&s_ng) % 41)) - 20)));
                }
                try specs.append(allocator, .{ .name = try std.fmt.allocPrint(allocator, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_i8", .{sh}), .dtype_str = "I8", .shape = .{ sh_rows, i_d, 0, 0 }, .ndim = 2, .data = row_i8 });
                try specs.append(allocator, .{ .name = try std.fmt.allocPrint(allocator, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_scale", .{sh}), .dtype_str = "F16", .shape = .{ sh_rows, 0, 0, 0 }, .ndim = 1, .data = row_sc });
            }
        }

        const lb: u32 = @intCast(0xA000 + l * 64);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}), &.{HCH}, lb + 1, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}), &.{ R_hc, HCH }, lb + 2, 0.0, 0.001);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}), &.{ HCH, R_hc }, lb + 3, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}), &.{ HC, HCH }, lb + 4, 0.0, 0.002);

        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}), &.{HCH}, lb + 5, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}), &.{ R_hc, HCH }, lb + 6, 0.0, 0.001);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}), &.{ HCH, R_hc }, lb + 7, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}), &.{ HC, HCH }, lb + 8, 0.0, 0.002);

        if (l != 3) {
            try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{l}), c_gdn, H, 8, false, lb + 9);
            try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{l}), vdim, H, 8, false, lb + 10);
            try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.out_proj", .{l}), H, vdim, 8, true, lb + 11);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}), &.{ h_v, H }, lb + 12, 0.0, 0.003);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}), &.{ h_v, H }, lb + 13, 0.0, 0.003);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}), &.{ c_gdn, 1, 4 }, lb + 14, 0.0, 0.01);
            try pushF32(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}), &.{h_v}, -1.2);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}), &.{h_v}, lb + 15, -0.4, 0.01);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}), &.{d_v}, lb + 16, 1.0, 0.004);
        } else {
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.q_proj", h_q * 2 * D, H, 8, false, lb + 9);
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.k_proj", h_kv * D, H, 8, true, lb + 10);
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.v_proj", h_kv * D, H, 8, true, lb + 11);
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.o_proj", H, h_q * D, 8, true, lb + 12);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.q_norm.weight", &.{D}, lb + 13, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.k_norm.weight", &.{D}, lb + 14, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", &.{ (i_h + 1) * i_d, H }, lb + 15, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight", &.{i_d}, lb + 16, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight", &.{i_d}, lb + 17, 0.0, 0.003);
        }

        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}), &.{ n_exp, H }, lb + 20, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}), &.{ 1, H }, lb + 21, 0.0, 0.003);
        try pushStackedV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l}), n_exp, 2, 2 * inter, H, false, lb + 22);
        try pushStackedV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l}), n_exp, 1, H, inter, true, lb + 23);
        try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj", .{l}), inter, H, 8, true, lb + 24);
        try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj", .{l}), inter, H, 8, true, lb + 25);
        try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj", .{l}), H, inter, 8, true, lb + 26);
    }

    // Write monolithic model.safetensors
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{\"__metadata__\":{\"quant_method\":\"hi2\"}");
    var off: usize = 0;
    for (specs.items) |sp| {
        try hdr.appendSlice(allocator, ",\"");
        try hdr.appendSlice(allocator, sp.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr.appendSlice(allocator, sp.dtype_str);
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        for (0..sp.ndim) |si| {
            if (si > 0) try hdr.append(allocator, ',');
            var tb: [32]u8 = undefined;
            try hdr.appendSlice(allocator, try std.fmt.bufPrint(&tb, "{d}", .{sp.shape[si]}));
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        var b0: [32]u8 = undefined;
        var b1: [32]u8 = undefined;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&b0, "{d}", .{off}));
        try hdr.append(allocator, ',');
        off += sp.data.len;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&b1, "{d}", .{off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    const st_p = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dir_path}, 0);
    defer allocator.free(st_p);
    const fd_rc = linux.open(st_p.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o600);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var lbuf: [8]u8 = undefined;
    std.mem.writeInt(u64, &lbuf, @intCast(hdr.items.len), .little);
    try util.common.writeAllFd(fd, &lbuf);
    try util.common.writeAllFd(fd, hdr.items);
    for (specs.items) |sp| try util.common.writeAllFd(fd, sp.data);
}

test "pack_qwen4 builds valid SHA256 HI2 v5 pack and mmap" {
    const allocator = std.testing.allocator;
    const tmp_dir = try createPrivateTmpDir(allocator, "/tmp/hix2_q4pack_test");
    defer {
        inline for (.{ "config.json", "model.safetensors", "model.hix2pack" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_dir, fname }, 0)) |p| {
                defer allocator.free(p);
                _ = linux.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, tmp_dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(tmp_dir);
    }
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);

    try writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);

    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);
    const hdr = try packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);

    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V5) != 0);
    try std.testing.expectEqual(@as(u32, 4), hdr.meta.num_layers);

    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream.deinit();
    try std.testing.expect(stream.getEntry("L1.ple.ngram.s0.row_i8") != null);
    try std.testing.expect(stream.getEntry("L0.moe.w13.hi2v5blob") != null);
    try std.testing.expect(stream.getEntry("L3.qsa.q.hi2v5blob") != null);

    const blob13 = try stream.readEntryAlloc(allocator, "L0.moe.w13.hi2v5blob");
    defer allocator.free(blob13);
    var descs: [16]abi.Hix2Hi2V5Desc = undefined;
    try hi2_v5.fillV5DescsFromBlob(blob13, 0x1000_0000, &descs);
    try std.testing.expectEqual(@as(u32, 512), descs[0].r_total);
    try std.testing.expectEqual(@as(u32, 2048), descs[0].k_cols);

    const mapped = try stream.mmapReadOnly();
    defer hix2pack.Hix2PackStream.munmapReadOnly(mapped);
    const ng_ent = stream.getEntry("L1.ple.ngram.s0.row_i8").?;
    const slice_off: usize = @intCast(stream.header.payload_offset + ng_ent.data_offset);
    try std.testing.expectEqual(@as(usize, 0), slice_off % hix2pack.ENTRY_PAYLOAD_ALIGN);
    try std.testing.expectEqual(@as(usize, ng_ent.byte_len), mapped[slice_off..][0..@intCast(ng_ent.byte_len)].len);

    // Modifying the safetensors shard in place must invalidate source_id and force a repack.
    const old_id = try stream.readEntryAlloc(allocator, "meta.source_id");
    defer allocator.free(old_id);
    {
        const st_p = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{tmp_dir}, 0);
        defer allocator.free(st_p);
        const rc = linux.open(st_p.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        const sz_rc = linux.lseek(fd, 0, linux.SEEK.END);
        try std.testing.expect(sz_rc > 16);
        _ = linux.lseek(fd, @intCast(sz_rc - 1), linux.SEEK.SET);
        var b: [1]u8 = undefined;
        _ = linux.read(fd, &b, 1);
        b[0] ^= 0x5A;
        _ = linux.lseek(fd, @intCast(sz_rc - 1), linux.SEEK.SET);
        try util.common.writeAllFd(fd, &b);
    }
    _ = try packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);
    var stream2 = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream2.deinit();
    const new_id = try stream2.readEntryAlloc(allocator, "meta.source_id");
    defer allocator.free(new_id);
    try std.testing.expect(!std.mem.eql(u8, old_id, new_id));
}
