const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const model_config = @import("../../loader/model_config.zig");
const pack_qwen4 = @import("../../loader/pack_qwen4.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const backend_mod = @import("../backend.zig");
const mm = @import("../../server/multimodal_decode.zig");
const api = @import("../../server/openai_anthropic.zig");
const io_uring_http = @import("../../server/io_uring_http.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");

pub const PleStorageMode = ngram.PleStorageMode;
pub const parsePleStorageMode = ngram.parsePleStorageMode;

pub const Qwen4EngineConfig = struct {
    max_seq_len: u32 = 8192,
    max_chunk: u32 = 256,
    max_active_seqs: usize = 2,
    served_model_name: []const u8 = "qwen4-35b-a3b",
    ple_storage: PleStorageMode = .auto,
};

pub const Qwen4Kernels = struct {
    // HyperConnections
    hc_expand: hal.KernelDesc,
    hc_norm: hal.KernelDesc,
    hc_silu_div: hal.KernelDesc,
    hc_gate_mix: hal.KernelDesc,
    hc_combine: hal.KernelDesc,
    // PLE
    ple_gate: hal.KernelDesc,
    ple_conv_add: hal.KernelDesc,
    // GDN
    gdn_conv_silu: hal.KernelDesc,
    gdn_step: hal.KernelDesc,
    // QSA
    qsa_prep: hal.KernelDesc,
    qsa_idx_prep: hal.KernelDesc,
    qsa_idx_ring_commit: hal.KernelDesc,
    qsa_idx_topk: hal.KernelDesc,
    qsa_attn: hal.KernelDesc,
    // MoE + Embed
    router_topk8: hal.KernelDesc,
    moe_combine: hal.KernelDesc,
    embed_int8: hal.KernelDesc,
    // Common ops
    dense_gemv: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    sample_logits: hal.KernelDesc,
    // HI2 v5.0 & MoE sort
    v5_fwht_quant: hal.KernelDesc,
    v5_unrot_out128: hal.KernelDesc,
    v5_gemv_a8: hal.KernelDesc,
    v5_gemm_a8: hal.KernelDesc,
    moe_sort_tiles: hal.KernelDesc,
};

fn loadMod(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) !hal.ModuleHandle {
    var path_buf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}.hsaco", .{ hsaco_dir, name });
    const elf = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(elf);
    return try device.loadHsaco(0, elf);
}

pub fn loadQwen4Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Qwen4Kernels {
    const hc_mod = try loadMod(allocator, io, device, hsaco_dir, "qwen4_hc");
    const ple_mod = try loadMod(allocator, io, device, hsaco_dir, "qwen4_ple");
    const gdn_mod = try loadMod(allocator, io, device, hsaco_dir, "qwen4_gdn");
    const qsa_mod = try loadMod(allocator, io, device, hsaco_dir, "qwen4_qsa");
    const moe_mod = try loadMod(allocator, io, device, hsaco_dir, "qwen4_moe");
    const common_mod = try loadMod(allocator, io, device, hsaco_dir, "common_ops");
    const v5_mod = try loadMod(allocator, io, device, hsaco_dir, "hi2_v5");
    const pa8_mod = try loadMod(allocator, io, device, hsaco_dir, "hi2_prefill_a8");

    return .{
        .hc_expand = try device.getKernel(hc_mod, "hix2_qwen4_hc_expand_f16"),
        .hc_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_norm_f16"),
        .hc_silu_div = try device.getKernel(hc_mod, "hix2_qwen4_hc_silu_div_f16"),
        .hc_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_gate_mix_f16"),
        .hc_combine = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_f16"),
        .ple_gate = try device.getKernel(ple_mod, "hix2_qwen4_ple_gate_f16"),
        .ple_conv_add = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_add_f16"),
        .gdn_conv_silu = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_f16"),
        .gdn_step = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_step_f32"),
        .qsa_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_prep_f16"),
        .qsa_idx_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_f16"),
        .qsa_idx_ring_commit = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_ring_commit_f16"),
        .qsa_idx_topk = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk"),
        .qsa_attn = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_f16"),
        .router_topk8 = try device.getKernel(moe_mod, "hix2_qwen4_router_topk8_f32"),
        .moe_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_f16"),
        .embed_int8 = try device.getKernel(moe_mod, "hix2_qwen4_embed_int8_f16"),
        .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
        .softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32"),
        .sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32"),
        .v5_fwht_quant = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8"),
        .v5_unrot_out128 = try device.getKernel(v5_mod, "hix2_v5_unrot_out_128"),
        .v5_gemv_a8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8"),
        .v5_gemm_a8 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8"),
        .moe_sort_tiles = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
    };
}

pub const V5WeightHandle = struct {
    blob: arena_mod.VramSlice,
    descs: arena_mod.VramSlice,
    desc0: abi.Hix2Hi2V5Desc,
    num_slices: u32,
    needs_pair_quant: bool,
};

pub const PleShardBacking = union(enum) {
    ram: struct {
        views: []ngram.ShardInt8View,
        i8_allocs: [][]align(64) u8,
        scale_allocs: [][]align(64) u8,
    },
    disk: []ngram.ShardDiskDesc,
};

pub const LayerPleWeights = struct {
    key_proj: arena_mod.VramSlice,
    value_proj: arena_mod.VramSlice,
    norm_key: arena_mod.VramSlice,
    norm_query: arena_mod.VramSlice,
    norm_conv: arena_mod.VramSlice,
    conv1d: arena_mod.VramSlice,
    layer_multipliers: []i64,
    ngram_offsets: []i64,
    ngram_vocab_sizes: []i64,
    ngram_spec: ngram.NgramTableSpec,
    ngram_backing: PleShardBacking,
};

pub const LayerGdnWeights = struct {
    qkv: V5WeightHandle,
    z: V5WeightHandle,
    out: V5WeightHandle,
    in_proj_a: arena_mod.VramSlice,
    in_proj_b: arena_mod.VramSlice,
    conv1d: arena_mod.VramSlice,
    a_log: arena_mod.VramSlice,
    dt_bias: arena_mod.VramSlice,
    norm: arena_mod.VramSlice,
};

pub const LayerQsaWeights = struct {
    q: V5WeightHandle,
    k: V5WeightHandle,
    v: V5WeightHandle,
    o: V5WeightHandle,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    idx_qk: arena_mod.VramSlice,
    idx_q_ln: arena_mod.VramSlice,
    idx_k_ln: arena_mod.VramSlice,
};

pub const LayerAttentionWeights = union(enum) {
    gdn: LayerGdnWeights,
    qsa: LayerQsaWeights,
};

pub const LayerHcWeights = struct {
    norm: arena_mod.VramSlice,
    down: arena_mod.VramSlice,
    up: arena_mod.VramSlice,
    inj: arena_mod.VramSlice,
};

pub const LayerMoeWeights = struct {
    gate: arena_mod.VramSlice,
    sh_gate_w: arena_mod.VramSlice,
    w13: V5WeightHandle,
    w2: V5WeightHandle,
    sh_gate: V5WeightHandle,
    sh_up: V5WeightHandle,
    sh_down: V5WeightHandle,
};

pub const LayerWeights = struct {
    ple: ?LayerPleWeights = null,
    ple_idx: usize = 0,
    attn_hc: LayerHcWeights,
    mlp_hc: LayerHcWeights,
    attn: LayerAttentionWeights,
    sub_idx: usize = 0, // GDN layer index or QSA layer index
    moe: LayerMoeWeights,
};

fn computeWeightVramBytes(entries: []const hix2pack.Hix2PackEntry, n_routed_experts: u32) usize {
    var vram_bytes: usize = 64 * 1024;
    for (entries) |ent| {
        if (std.mem.startsWith(u8, ent.name, "meta.")) continue;
        if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) continue;
        if (std.mem.endsWith(u8, ent.name, ".ple.layer_multipliers") or
            std.mem.endsWith(u8, ent.name, ".ple.ngram_offsets") or
            std.mem.endsWith(u8, ent.name, ".ple.ngram_vocab_sizes"))
        {
            continue;
        }
        vram_bytes += std.mem.alignForward(usize, @max(@as(usize, @intCast(ent.byte_len)), 64), 128) + 256;
        if (std.mem.endsWith(u8, ent.name, ".hi2v5blob")) {
            const desc_bytes = @as(usize, n_routed_experts) * @sizeOf(abi.Hix2Hi2V5Desc);
            vram_bytes += std.mem.alignForward(usize, @max(desc_bytes, 64), 128) + 256;
        }
    }
    return vram_bytes;
}

fn computePerSlotStateBytes(mc: *const model_config.ModelConfig, num_ple: usize, num_gdn: usize, num_qsa: usize, max_seq: usize) usize {
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const h_k: usize = @intCast(mc.linear_num_key_heads);
    const d_k: usize = @intCast(mc.linear_key_head_dim);
    const h_v: usize = @intCast(mc.linear_num_value_heads);
    const d_v: usize = @intCast(mc.linear_value_head_dim);
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v;
    const h_kv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) - 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) - 1);
    const num_blocks: usize = (max_seq + 15) / 16;
    const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const qsa_kv_sz = num_blocks * 2 * h_kv * 16 * D * 2;
    const qsa_ring_sz = i_comp * i_d * 2;
    const qsa_comp_sz = num_comp_blocks * i_d * 2;

    return num_ple * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
        num_gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
        num_qsa * (std.mem.alignForward(usize, qsa_kv_sz, 256) + std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + 768);
}

fn countPleLayers(mc: *const model_config.ModelConfig) usize {
    var n: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) n += 1;
    }
    return n;
}

/// Byte stride between per-PLE-layer `ple_e` slices for a chunk of `m` tokens. Every PLE
/// layer of a chunk owns its own slice, so all layers are uploaded once before the first
/// kernel of the chunk is queued and no host write ever lands on a buffer the GPU may still read.
fn pleEStrideBytes(m: usize, ple_emb_dim: usize) usize {
    return std.mem.alignForward(usize, m * ple_emb_dim * 2, 256);
}

/// Upper bound on `hix2_moe_sort_tiles_prefill`'s `num_ctas` for `pairs` routed pairs:
/// sum_e ceil(c_e / bm) <= (pairs + (bm - 1) * nonempty) / bm, nonempty <= min(pairs, n_exp).
/// Launching this fixed grid lets `hix2_v5_gemm_a8` read the device-side count itself
/// (CTAs with `bx >= *num_ctas` exit before touching LDS), with no host readback.
pub fn moeMaxCtas(pairs: u32, n_exp: u32, bm: u32) u32 {
    const nonempty: u64 = @min(pairs, n_exp);
    return @intCast((@as(u64, pairs) + (@as(u64, bm) - 1) * nonempty) / bm);
}

fn computeScratchSizes(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize) [44]usize {
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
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
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const top_k: usize = @intCast(mc.num_experts_per_tok);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(mc.intermediate_size);
    const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);
    const vocab_size: usize = @intCast(mc.vocab_size);
    const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
    const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
    const max_pairs: usize = max_m * top_k;
    const max_ctas: usize = (max_pairs + 31) / 32 + n_exp;
    const qsa_score_stride = max_seq / i_comp + 1;
    const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
    const num_ple = @max(@as(usize, 1), countPleLayers(mc));

    return .{
        max_m * 4,
        max_m * H * 2,
        max_m * HCH * 2,
        max_m * HCH * 2,
        max_m * R_hc * 2,
        max_m * HCH * 2,
        max_m * HC * 2,
        max_m * H * 2,
        max_m * H * 2,
        num_ple * pleEStrideBytes(max_m, ple_emb_dim),
        max_m * HCH * 2,
        max_m * H * 2,
        max_m * HCH * 2,
        max_m * HCH * 2,
        max_m * c_gdn * 2,
        max_m * vdim * 2,
        max_m * h_v * 2,
        max_m * h_v * 2,
        max_m * vdim * 2,
        max_m * h_q * 2 * D * 2,
        max_m * h_kv * D * 2,
        max_m * h_kv * D * 2,
        max_m * h_q * D * 2,
        max_m * h_q * D * 2,
        max_m * (i_h + 1) * i_d * 2,
        max_m * i_h * i_d * 2,
        max_m * qsa_score_stride * 4,
        max_m * max_sel * 4,
        max_m * 4,
        max_m * h_q * D * 2,
        max_pairs * 4,
        max_pairs * 4,
        max_pairs * 4,
        max_ctas * @sizeOf(abi.Hix2MoeCtaInfo),
        64,
        max_pairs * x_i8_max_cols,
        max_pairs * 4,
        max_pairs * 2 * inter * 2,
        max_pairs * H * 2,
        max_m * 2 * sh_inter * 2,
        max_m * H * 2,
        H * 2,
        vocab_size * 4,
        64,
    };
}

fn computeScratchVramBytes(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize) usize {
    const scratch_sizes = computeScratchSizes(mc, max_seq, max_m);
    var scratch_bytes: usize = 64 * 1024;
    for (scratch_sizes) |sz| scratch_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
    return scratch_bytes;
}

pub const Qwen4VramEstimate = struct {
    weights_bytes: u64,
    per_slot_bytes: u64,
    scratch_bytes: u64,
};

pub fn estimateServingVramFromPack(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
) !Qwen4VramEstimate {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    try pack_qwen4.validateQwen4KernelInvariants(&mc);

    var num_ple: usize = 0;
    var num_gdn: usize = 0;
    var num_qsa: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) num_ple += 1;
        if (mc.isFullAttnLayer(@intCast(l))) num_qsa += 1 else num_gdn += 1;
    }
    const w_bytes = computeWeightVramBytes(stream.entries, mc.n_routed_experts);
    const s_bytes = computePerSlotStateBytes(&mc, num_ple, num_gdn, num_qsa, @intCast(max_seq));
    const est_scratch = computeScratchVramBytes(&mc, @intCast(max_seq), @intCast(max_chunk));
    return .{
        .weights_bytes = w_bytes,
        .per_slot_bytes = s_bytes,
        .scratch_bytes = est_scratch,
    };
}

pub const Qwen4Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    mc: model_config.ModelConfig,
    stream: ?hix2pack.Hix2PackStream,
    ple_storage: ngram.PleStorageMode,
    ple_total_bytes: u64,
    weights_arena: arena_mod.VramArena,
    is_real_weights: bool,

    embed_row_i8: arena_mod.VramSlice,
    embed_row_scale: arena_mod.VramSlice,
    final_hc_norm: arena_mod.VramSlice,
    final_hc_down: arena_mod.VramSlice,
    final_hc_up: arena_mod.VramSlice,
    lm_head: V5WeightHandle,

    layers: []LayerWeights,
    num_ple_layers: usize,
    num_gdn_layers: usize,
    num_qsa_layers: usize,

    fn uploadEntry(self: *Qwen4Weights, name: []const u8) !arena_mod.VramSlice {
        const bytes = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(bytes);
        return try self.weights_arena.allocUpload(self.device, bytes, 128);
    }

    fn uploadV5Blob(self: *Qwen4Weights, name: []const u8) !V5WeightHandle {
        const blob_bytes = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(blob_bytes);
        if (blob_bytes.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) return error.InvalidBlob;
        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts == 0) {
            return error.InvalidBlobMagic;
        }
        const n_slices: usize = hdr.num_experts;
        const blob_slice = try self.weights_arena.allocUpload(self.device, blob_bytes, 128);
        const descs_host = try self.allocator.alloc(abi.Hix2Hi2V5Desc, n_slices);
        defer self.allocator.free(descs_host);
        try hi2_v5.fillV5DescsFromBlob(blob_bytes, blob_slice.va, descs_host);
        const descs_slice = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(descs_host), 128);
        const d0 = descs_host[0];
        var needs_pair = (n_slices > 1 and d0.inv_col_scale_va != 0);
        if (!needs_pair and n_slices > 1) {
            for (descs_host[1..]) |dj| {
                if (dj.inv_col_scale_va != 0 or dj.rot_in != d0.rot_in or dj.col_off != d0.col_off) {
                    needs_pair = true;
                    break;
                }
            }
        }
        return .{
            .blob = blob_slice,
            .descs = descs_slice,
            .desc0 = d0,
            .num_slices = hdr.num_experts,
            .needs_pair_quant = needs_pair,
        };
    }

    fn readI64Array(self: *const Qwen4Weights, name: []const u8) ![]i64 {
        const raw = try self.stream.?.readEntryAlloc(self.allocator, name);
        defer self.allocator.free(raw);
        if ((raw.len % 8) != 0) return error.CorruptPack;
        const n = raw.len / 8;
        const out = try self.allocator.alloc(i64, n);
        const src: [*]const i64 = @ptrCast(@alignCast(raw.ptr));
        @memcpy(out, src[0..n]);
        return out;
    }

    fn freePleBacking(allocator: std.mem.Allocator, backing: PleShardBacking) void {
        switch (backing) {
            .ram => |rb| {
                for (rb.i8_allocs) |b| allocator.free(b);
                for (rb.scale_allocs) |b| allocator.free(b);
                allocator.free(rb.i8_allocs);
                allocator.free(rb.scale_allocs);
                allocator.free(rb.views);
            },
            .disk => |descs| allocator.free(descs),
        }
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        ple_storage_req: ngram.PleStorageMode,
    ) !Qwen4Weights {
        var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, true, false);
        var stream_owned = true;
        errdefer if (stream_owned) stream.deinit();
        if ((stream.header.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) == 0 or
            (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V5) == 0)
        {
            return error.UnsupportedPackFormat;
        }

        const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
        defer allocator.free(cfg_bytes);
        var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
        if (try stream.readEntryOptAlloc(allocator, "meta.generation_config_json")) |gb| {
            defer allocator.free(gb);
            mc.applyGenerationConfigJson(allocator, gb);
        }
        try pack_qwen4.validateQwen4KernelInvariants(&mc);

        var ple_total_bytes: u64 = 0;
        for (stream.entries) |ent| {
            if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) {
                ple_total_bytes += ent.byte_len;
            }
        }
        const ple_mode = ngram.resolvePleStorageMode(ple_storage_req, ple_total_bytes);

        const vram_bytes = computeWeightVramBytes(stream.entries, mc.n_routed_experts);

        var weights_arena = try arena_mod.VramArena.init(device, 0, vram_bytes, mem_kind);
        errdefer weights_arena.deinit(device);

        const num_layers: usize = @intCast(mc.num_hidden_layers);
        const layers = try allocator.alloc(LayerWeights, num_layers);
        errdefer allocator.free(layers);

        var self = Qwen4Weights{
            .allocator = allocator,
            .device = device,
            .mc = mc,
            .stream = stream,
            .ple_storage = ple_mode,
            .ple_total_bytes = ple_total_bytes,
            .weights_arena = weights_arena,
            .is_real_weights = num_layers >= 40,
            .embed_row_i8 = undefined,
            .embed_row_scale = undefined,
            .final_hc_norm = undefined,
            .final_hc_down = undefined,
            .final_hc_up = undefined,
            .lm_head = undefined,
            .layers = layers,
            .num_ple_layers = 0,
            .num_gdn_layers = 0,
            .num_qsa_layers = 0,
        };
        stream_owned = false;
        errdefer if (self.stream) |*s| s.deinit();

        const emb_i8_ent = self.stream.?.getEntry("embed.row_i8") orelse return error.MissingPackEntry;
        if (emb_i8_ent.ndim != 2 or
            emb_i8_ent.shape[0] < @as(usize, @intCast(mc.vocab_size)) or
            emb_i8_ent.shape[1] != @as(usize, @intCast(mc.hidden_size)))
        {
            return error.ShapeMismatch;
        }
        const emb_scale_ent = self.stream.?.getEntry("embed.row_scale") orelse return error.MissingPackEntry;
        if (emb_scale_ent.ndim != 1 or emb_scale_ent.shape[0] != emb_i8_ent.shape[0]) {
            return error.ShapeMismatch;
        }

        self.embed_row_i8 = try self.uploadEntry("embed.row_i8");
        self.embed_row_scale = try self.uploadEntry("embed.row_scale");
        self.final_hc_norm = try self.uploadEntry("final_hc.norm");
        self.final_hc_down = try self.uploadEntry("final_hc.down");
        self.final_hc_up = try self.uploadEntry("final_hc.up");
        self.lm_head = try self.uploadV5Blob("lm_head.hi2v5blob");

        var loaded_layers: usize = 0;
        errdefer {
            for (self.layers[0..loaded_layers]) |*lw| {
                if (lw.ple) |*p| {
                    allocator.free(p.layer_multipliers);
                    allocator.free(p.ngram_offsets);
                    allocator.free(p.ngram_vocab_sizes);
                    freePleBacking(allocator, p.ngram_backing);
                }
            }
        }

        var nbuf: [256]u8 = undefined;
        const n_parts: usize = @intCast(mc.split_ngram_parts);
        for (0..num_layers) |l| {
            var lw: LayerWeights = undefined;
            lw.ple = null;
            lw.ple_idx = 0;

            if (mc.isPleLayer(@intCast(l))) {
                const mults = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}));
                errdefer allocator.free(mults);
                const offs = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}));
                errdefer allocator.free(offs);
                const vszs = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}));
                errdefer allocator.free(vszs);

                const head_dim: u32 = if (mults.len > 0) mc.ple_embed_dim / @as(u32, @intCast(offs.len)) else 128;
                const spec = ngram.computeTableSpec(vszs, @intCast(n_parts), mc.make_ngram_vocab_size_divisible_by, head_dim);

                var backing: PleShardBacking = undefined;
                if (ple_mode == .ram) {
                    const views = try allocator.alloc(ngram.ShardInt8View, n_parts);
                    errdefer allocator.free(views);
                    const i8_allocs = try allocator.alloc([]align(64) u8, n_parts);
                    errdefer allocator.free(i8_allocs);
                    const scale_allocs = try allocator.alloc([]align(64) u8, n_parts);
                    errdefer allocator.free(scale_allocs);

                    var loaded_shards: usize = 0;
                    errdefer {
                        for (0..loaded_shards) |si| {
                            allocator.free(i8_allocs[si]);
                            allocator.free(scale_allocs[si]);
                        }
                    }

                    const sref = &(self.stream.?);
                    for (0..n_parts) |s| {
                        const i8_raw = try sref.readEntryAllocDropCache(allocator, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s }));
                        errdefer allocator.free(i8_raw);
                        const sc_raw = try sref.readEntryAllocDropCache(allocator, try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s }));
                        errdefer allocator.free(sc_raw);
                        if ((sc_raw.len % 2) != 0) return error.CorruptPack;
                        const rows = sc_raw.len / 2;
                        if (i8_raw.len != rows * @as(usize, head_dim)) return error.CorruptPack;

                        i8_allocs[s] = i8_raw;
                        scale_allocs[s] = sc_raw;
                        views[s] = .{
                            .rows = rows,
                            .row_i8 = @as([*]const i8, @ptrCast(i8_raw.ptr))[0..i8_raw.len],
                            .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_raw.ptr)))[0..rows],
                        };
                        loaded_shards = s + 1;
                    }
                    backing = .{ .ram = .{
                        .views = views,
                        .i8_allocs = i8_allocs,
                        .scale_allocs = scale_allocs,
                    } };
                } else {
                    const descs = try allocator.alloc(ngram.ShardDiskDesc, n_parts);
                    errdefer allocator.free(descs);
                    const sref = &(self.stream.?);
                    for (0..n_parts) |s| {
                        const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                        const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                        if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                        const rows: usize = @intCast(sc_ent.byte_len / 2);
                        if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                        descs[s] = .{
                            .rows = rows,
                            .i8_file_off = sref.header.payload_offset + i8_ent.data_offset,
                            .scale_file_off = sref.header.payload_offset + sc_ent.data_offset,
                        };
                    }
                    backing = .{ .disk = descs };
                }
                errdefer freePleBacking(allocator, backing);

                lw.ple = .{
                    .key_proj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l})),
                    .value_proj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l})),
                    .norm_key = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l})),
                    .norm_query = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l})),
                    .norm_conv = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l})),
                    .conv1d = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l})),
                    .layer_multipliers = mults,
                    .ngram_offsets = offs,
                    .ngram_vocab_sizes = vszs,
                    .ngram_spec = spec,
                    .ngram_backing = backing,
                };
                lw.ple_idx = self.num_ple_layers;
                self.num_ple_layers += 1;
            }

            lw.attn_hc = .{
                .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l})),
                .down = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l})),
                .up = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l})),
                .inj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l})),
            };
            lw.mlp_hc = .{
                .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l})),
                .down = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l})),
                .up = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l})),
                .inj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l})),
            };

            if (!mc.isFullAttnLayer(@intCast(l))) {
                lw.attn = .{ .gdn = .{
                    .qkv = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.hi2v5blob", .{l})),
                    .z = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.hi2v5blob", .{l})),
                    .out = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.hi2v5blob", .{l})),
                    .in_proj_a = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l})),
                    .in_proj_b = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l})),
                    .conv1d = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l})),
                    .a_log = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l})),
                    .dt_bias = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l})),
                    .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l})),
                } };
                lw.sub_idx = self.num_gdn_layers;
                self.num_gdn_layers += 1;
            } else {
                lw.attn = .{ .qsa = .{
                    .q = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.hi2v5blob", .{l})),
                    .k = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v5blob", .{l})),
                    .v = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v5blob", .{l})),
                    .o = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.hi2v5blob", .{l})),
                    .q_norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l})),
                    .k_norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l})),
                    .idx_qk = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l})),
                    .idx_q_ln = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l})),
                    .idx_k_ln = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l})),
                } };
                lw.sub_idx = self.num_qsa_layers;
                self.num_qsa_layers += 1;
            }

            lw.moe = .{
                .gate = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l})),
                .sh_gate_w = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l})),
                .w13 = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l})),
                .w2 = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l})),
                .sh_gate = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v5blob", .{l})),
                .sh_up = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v5blob", .{l})),
                .sh_down = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v5blob", .{l})),
            };

            self.layers[l] = lw;
            loaded_layers = l + 1;
        }

        if (self.ple_storage == .ram or self.num_ple_layers == 0) {
            if (self.stream) |*s| s.deinit();
            self.stream = null;
        }

        return self;
    }

    pub fn deinit(self: *Qwen4Weights) void {
        for (self.layers) |*lw| {
            if (lw.ple) |*p| {
                self.allocator.free(p.layer_multipliers);
                self.allocator.free(p.ngram_offsets);
                self.allocator.free(p.ngram_vocab_sizes);
                freePleBacking(self.allocator, p.ngram_backing);
            }
        }
        self.allocator.free(self.layers);
        self.weights_arena.deinit(self.device);
        if (self.stream) |*s| s.deinit();
    }
};

const Qwen4WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

pub const Qwen4SeqSlot = struct {
    in_use: bool = false,
    req_id: u64 = 0,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: u32 = 0,
    history: std.ArrayList(u32) = .empty,

    ple_conv_state: []arena_mod.VramSlice,
    gdn_conv_state: []arena_mod.VramSlice,
    gdn_rec_state: []arena_mod.VramSlice,
    qsa_kv_pool: []arena_mod.VramSlice,
    qsa_idx_k_ring: []arena_mod.VramSlice,
    qsa_idx_k_comp: []arena_mod.VramSlice,
};

pub const Qwen4Scratch = struct {
    tok_ids: arena_mod.VramSlice,
    x: arena_mod.VramSlice,
    s: arena_mod.VramSlice,
    s_hat: arena_mod.VramSlice,
    hc_u: arena_mod.VramSlice,
    hc_g: arena_mod.VramSlice,
    hc_inj: arena_mod.VramSlice,
    blk_in: arena_mod.VramSlice,
    sub_out: arena_mod.VramSlice,

    ple_e: arena_mod.VramSlice,
    ple_key: arena_mod.VramSlice,
    ple_val: arena_mod.VramSlice,
    ple_gated: arena_mod.VramSlice,
    ple_conv_in: arena_mod.VramSlice,

    gdn_qkv: arena_mod.VramSlice,
    gdn_z: arena_mod.VramSlice,
    gdn_a: arena_mod.VramSlice,
    gdn_b: arena_mod.VramSlice,
    gdn_out: arena_mod.VramSlice,

    qsa_q_gate: arena_mod.VramSlice,
    qsa_k: arena_mod.VramSlice,
    qsa_v: arena_mod.VramSlice,
    qsa_q: arena_mod.VramSlice,
    qsa_gate: arena_mod.VramSlice,
    qsa_idx_qk: arena_mod.VramSlice,
    qsa_idx_q: arena_mod.VramSlice,
    qsa_scores: arena_mod.VramSlice,
    qsa_sel_blocks: arena_mod.VramSlice,
    qsa_sel_counts: arena_mod.VramSlice,
    qsa_attn_out: arena_mod.VramSlice,

    rids: arena_mod.VramSlice,
    rwts: arena_mod.VramSlice,
    srt: arena_mod.VramSlice,
    cta: arena_mod.VramSlice,
    ncta: arena_mod.VramSlice,
    x_i8: arena_mod.VramSlice,
    x_sc: arena_mod.VramSlice,
    gu: arena_mod.VramSlice,
    r_out: arena_mod.VramSlice,
    sh_gu: arena_mod.VramSlice,
    sh_out: arena_mod.VramSlice,
    final_h: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,
};

pub const Qwen4Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: hal.Signal,
    cfg: Qwen4EngineConfig,
    k: Qwen4Kernels,
    w: Qwen4Weights,

    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    block_table: arena_mod.VramSlice,
    scratch: Qwen4Scratch,
    slots: []Qwen4SeqSlot,

    waiting: std.ArrayList(Qwen4WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,

    default_eos_ids: [4]u32 = .{ 0, 0, 0, 0 },
    default_eos_count: u8 = 0,

    zero_host: []u8,
    host_ngram_rids: []u64,
    host_ngram_f16: []u16,
    disk_ple_jobs: []ngram.DiskPleReader.GatherJob,
    disk_ple_reader: ?ngram.DiskPleReader = null,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: Qwen4EngineConfig,
    ) !*Qwen4Engine {
        const eng = try allocator.create(Qwen4Engine);
        errdefer allocator.destroy(eng);

        const kernels = try loadQwen4Kernels(allocator, io, device, hsaco_dir);
        const drain_sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, drain_sig);
        var weights = try Qwen4Weights.initFromPack(allocator, device, mem_kind, pack_path, cfg.ple_storage);
        errdefer weights.deinit();

        var disk_ple_reader: ?ngram.DiskPleReader = null;
        if (weights.ple_storage == .disk and weights.num_ple_layers > 0) {
            var max_hd: usize = 128;
            for (weights.layers) |*lw| {
                if (lw.ple) |*p| {
                    max_hd = @max(max_hd, @as(usize, @intCast(p.ngram_spec.head_dim)));
                }
            }
            disk_ple_reader = try ngram.DiskPleReader.init(allocator, weights.stream.?.fd, max_hd);
        }
        errdefer if (disk_ple_reader) |*dr| dr.deinit();

        const mc = &weights.mc;
        const max_m: usize = @intCast(cfg.max_chunk);
        const max_seq: usize = @intCast(cfg.max_seq_len);
        const H: usize = @intCast(mc.hidden_size);
        const HC: usize = @intCast(mc.hc_count);
        const HCH: usize = HC * H;
        const R_hc: usize = @intCast(mc.hc_lowrank);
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
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const top_k: usize = @intCast(mc.num_experts_per_tok);
        const n_exp: usize = @intCast(mc.n_routed_experts);
        const inter: usize = @intCast(mc.intermediate_size);
        const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);
        const vocab_size: usize = @intCast(mc.vocab_size);
        const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) - 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
        const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) - 1);
        const blk_sz: usize = 16;
        const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
        const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;
        const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
        const max_pairs: usize = max_m * top_k;
        const max_ctas: usize = (max_pairs + 31) / 32 + n_exp;

        // Compute per-slot state arena size
        const ple_st_sz = HCH * ple_k_m1_dil * 2;
        const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
        const gdn_rec_sz = h_v * d_v * d_k * 4;
        const qsa_kv_sz = num_blocks * 2 * h_kv * blk_sz * D * 2;
        const qsa_ring_sz = i_comp * i_d * 2;
        const qsa_comp_sz = num_comp_blocks * i_d * 2;

        const max_zero_sz = @max(ple_st_sz, @max(gdn_cst_sz, @max(gdn_rec_sz, qsa_ring_sz)));
        const zero_host = try allocator.alloc(u8, max_zero_sz);
        errdefer allocator.free(zero_host);
        @memset(zero_host, 0);

        const max_ngram_heads: usize = @as(usize, @intCast(mc.ngram_size)) * @as(usize, @intCast(mc.heads_per_ngram));
        const num_ple_slices: usize = @max(@as(usize, 1), weights.num_ple_layers);
        const host_ngram_rids = try allocator.alloc(u64, num_ple_slices * max_m * @max(@as(usize, 1), max_ngram_heads));
        errdefer allocator.free(host_ngram_rids);
        const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
        const host_ngram_f16 = try allocator.alloc(u16, num_ple_slices * pleEStrideBytes(max_m, ple_emb_dim) / 2);
        errdefer allocator.free(host_ngram_f16);
        const disk_ple_jobs = try allocator.alloc(ngram.DiskPleReader.GatherJob, num_ple_slices);
        errdefer allocator.free(disk_ple_jobs);

        const per_slot_state = computePerSlotStateBytes(mc, weights.num_ple_layers, weights.num_gdn_layers, weights.num_qsa_layers, max_seq);
        const state_bytes = cfg.max_active_seqs * per_slot_state + std.mem.alignForward(usize, num_blocks * 4, 256) + 8192;

        var state_arena = try arena_mod.VramArena.init(device, 0, state_bytes, mem_kind);
        errdefer state_arena.deinit(device);

        const bt_host = try allocator.alloc(u32, num_blocks);
        defer allocator.free(bt_host);
        for (bt_host, 0..) |*b, idx| b.* = @intCast(idx);
        const block_table = try state_arena.allocUpload(device, std.mem.sliceAsBytes(bt_host), 256);

        const slots = try allocator.alloc(Qwen4SeqSlot, cfg.max_active_seqs);
        errdefer allocator.free(slots);
        var slots_inited: usize = 0;
        errdefer {
            for (slots[0..slots_inited]) |*sl| {
                allocator.free(sl.ple_conv_state);
                allocator.free(sl.gdn_conv_state);
                allocator.free(sl.gdn_rec_state);
                allocator.free(sl.qsa_kv_pool);
                allocator.free(sl.qsa_idx_k_ring);
                allocator.free(sl.qsa_idx_k_comp);
            }
        }
        for (0..cfg.max_active_seqs) |si| {
            const p_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_ple_layers);
            errdefer allocator.free(p_arr);
            for (p_arr) |*v| v.* = try state_arena.alloc(ple_st_sz, 256);

            const gc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_gdn_layers);
            errdefer allocator.free(gc_arr);
            for (gc_arr) |*v| v.* = try state_arena.alloc(gdn_cst_sz, 256);

            const gr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_gdn_layers);
            errdefer allocator.free(gr_arr);
            for (gr_arr) |*v| v.* = try state_arena.alloc(gdn_rec_sz, 256);

            const qkv_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
            errdefer allocator.free(qkv_arr);
            for (qkv_arr) |*v| v.* = try state_arena.alloc(qsa_kv_sz, 256);

            const qr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
            errdefer allocator.free(qr_arr);
            for (qr_arr) |*v| v.* = try state_arena.alloc(qsa_ring_sz, 256);

            const qc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
            errdefer allocator.free(qc_arr);
            for (qc_arr) |*v| v.* = try state_arena.alloc(qsa_comp_sz, 256);

            slots[si] = .{
                .ple_conv_state = p_arr,
                .gdn_conv_state = gc_arr,
                .gdn_rec_state = gr_arr,
                .qsa_kv_pool = qkv_arr,
                .qsa_idx_k_ring = qr_arr,
                .qsa_idx_k_comp = qc_arr,
            };
            slots_inited = si + 1;
        }

        const qsa_score_stride = max_seq / i_comp + 1;
        const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
        const scratch_bytes = computeScratchVramBytes(mc, max_seq, max_m);

        var scratch_arena = try arena_mod.VramArena.init(device, 0, scratch_bytes, mem_kind);
        errdefer scratch_arena.deinit(device);

        const scratch = Qwen4Scratch{
            .tok_ids = try scratch_arena.alloc(max_m * 4, 256),
            .x = try scratch_arena.alloc(max_m * H * 2, 256),
            .s = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .s_hat = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .hc_u = try scratch_arena.alloc(max_m * R_hc * 2, 256),
            .hc_g = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .hc_inj = try scratch_arena.alloc(max_m * HC * 2, 256),
            .blk_in = try scratch_arena.alloc(max_m * H * 2, 256),
            .sub_out = try scratch_arena.alloc(max_m * H * 2, 256),
            .ple_e = try scratch_arena.alloc(num_ple_slices * pleEStrideBytes(max_m, ple_emb_dim), 256),
            .ple_key = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .ple_val = try scratch_arena.alloc(max_m * H * 2, 256),
            .ple_gated = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .ple_conv_in = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .gdn_qkv = try scratch_arena.alloc(max_m * c_gdn * 2, 256),
            .gdn_z = try scratch_arena.alloc(max_m * vdim * 2, 256),
            .gdn_a = try scratch_arena.alloc(max_m * h_v * 2, 256),
            .gdn_b = try scratch_arena.alloc(max_m * h_v * 2, 256),
            .gdn_out = try scratch_arena.alloc(max_m * vdim * 2, 256),
            .qsa_q_gate = try scratch_arena.alloc(max_m * h_q * 2 * D * 2, 256),
            .qsa_k = try scratch_arena.alloc(max_m * h_kv * D * 2, 256),
            .qsa_v = try scratch_arena.alloc(max_m * h_kv * D * 2, 256),
            .qsa_q = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
            .qsa_gate = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
            .qsa_idx_qk = try scratch_arena.alloc(max_m * (i_h + 1) * i_d * 2, 256),
            .qsa_idx_q = try scratch_arena.alloc(max_m * i_h * i_d * 2, 256),
            .qsa_scores = try scratch_arena.alloc(max_m * qsa_score_stride * 4, 256),
            .qsa_sel_blocks = try scratch_arena.alloc(max_m * max_sel * 4, 256),
            .qsa_sel_counts = try scratch_arena.alloc(max_m * 4, 256),
            .qsa_attn_out = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
            .rids = try scratch_arena.alloc(max_pairs * 4, 256),
            .rwts = try scratch_arena.alloc(max_pairs * 4, 256),
            .srt = try scratch_arena.alloc(max_pairs * 4, 256),
            .cta = try scratch_arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 256),
            .ncta = try scratch_arena.alloc(64, 256),
            .x_i8 = try scratch_arena.alloc(max_pairs * x_i8_max_cols, 256),
            .x_sc = try scratch_arena.alloc(max_pairs * 4, 256),
            .gu = try scratch_arena.alloc(max_pairs * 2 * inter * 2, 256),
            .r_out = try scratch_arena.alloc(max_pairs * H * 2, 256),
            .sh_gu = try scratch_arena.alloc(max_m * 2 * sh_inter * 2, 256),
            .sh_out = try scratch_arena.alloc(max_m * H * 2, 256),
            .final_h = try scratch_arena.alloc(H * 2, 256),
            .logits = try scratch_arena.alloc(vocab_size * 4, 256),
            .out_tok = try scratch_arena.alloc(64, 256),
        };

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .drain_sig = drain_sig,
            .cfg = cfg,
            .k = kernels,
            .w = weights,
            .state_arena = state_arena,
            .scratch_arena = scratch_arena,
            .block_table = block_table,
            .scratch = scratch,
            .slots = slots,
            .zero_host = zero_host,
            .host_ngram_rids = host_ngram_rids,
            .host_ngram_f16 = host_ngram_f16,
            .disk_ple_jobs = disk_ple_jobs,
            .disk_ple_reader = disk_ple_reader,
        };
        eng.setEosTokens(mc.eosTokenSlice());
        return eng;
    }

    pub fn deinit(self: *Qwen4Engine) void {
        var gpu_idle = true;
        self.device.submitBarrier(self.q, &.{}, &self.drain_sig) catch {
            gpu_idle = false;
        };
        if (gpu_idle) {
            self.device.waitSignal(self.q, &self.drain_sig, 5_000_000_000) catch {
                gpu_idle = false;
            };
        }

        for (self.waiting.items) |wr| self.allocator.free(wr.prompt_tokens);
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            sl.history.deinit(self.allocator);
            self.allocator.free(sl.ple_conv_state);
            self.allocator.free(sl.gdn_conv_state);
            self.allocator.free(sl.gdn_rec_state);
            self.allocator.free(sl.qsa_kv_pool);
            self.allocator.free(sl.qsa_idx_k_ring);
            self.allocator.free(sl.qsa_idx_k_comp);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.zero_host);
        self.allocator.free(self.host_ngram_rids);
        self.allocator.free(self.host_ngram_f16);
        self.allocator.free(self.disk_ple_jobs);
        if (self.disk_ple_reader) |*dr| dr.deinit();
        if (gpu_idle) {
            self.scratch_arena.deinit(self.device);
            self.state_arena.deinit(self.device);
            self.w.deinit();
            self.device.freeSignal(0, self.drain_sig);
        } else {
            std.debug.print("[ERROR] Qwen4Engine.deinit: GPU queue failed to drain; retaining VRAM arenas to avoid UAF\n", .{});
        }
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *Qwen4Engine, ids: []const u32) void {
        var n: u8 = 0;
        for (ids) |id| {
            var dup = false;
            for (self.default_eos_ids[0..n]) |ex| {
                if (ex == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and n < self.default_eos_ids.len) {
                self.default_eos_ids[n] = id;
                n += 1;
            }
        }
        self.default_eos_count = n;
    }

    fn isEosToken(self: *const Qwen4Engine, req_eos: ?u32, tok: u32) bool {
        if (req_eos) |re| {
            if (tok == re) return true;
        }
        for (self.default_eos_ids[0..self.default_eos_count]) |eid| {
            if (tok == eid) return true;
        }
        return false;
    }

    fn zeroSlotState(self: *Qwen4Engine, sl: *const Qwen4SeqSlot) !void {
        for (sl.ple_conv_state) |s| try self.state_arena.copyIn(self.device, s, self.zero_host[0..s.size]);
        for (sl.gdn_conv_state) |s| try self.state_arena.copyIn(self.device, s, self.zero_host[0..s.size]);
        for (sl.gdn_rec_state) |s| try self.state_arena.copyIn(self.device, s, self.zero_host[0..s.size]);
        for (sl.qsa_idx_k_ring) |s| try self.state_arena.copyIn(self.device, s, self.zero_host[0..s.size]);
    }

    fn submitDense(self: *Qwen4Engine, x_va: u64, w_va: u64, out_va: u64, m_tokens: u32, n_rows: u32, k_cols: u32) !void {
        const args = abi.Hix2DenseGemvArgs{
            .x_va = x_va,
            .w_va = w_va,
            .out_f16_va = out_va,
            .out_f32_va = 0,
            .m_tokens = m_tokens,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .use_slc = 0,
        };
        try self.device.submitKernel(self.q, self.k.dense_gemv, .{ (n_rows + 1) / 2, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null);
    }

    fn submitV5Dense(
        self: *Qwen4Engine,
        x_va: u64,
        vh: V5WeightHandle,
        out_va: u64,
        m_tokens: u32,
        out_stride: u32,
        out_f32: bool,
    ) !void {
        const d0 = vh.desc0;
        const fq_args = abi.Hix2FwhtQuantI8Args{
            .x_va = x_va,
            .inv_col_scale_va = d0.inv_col_scale_va,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = self.scratch.x_i8.va,
            .out_sc_va = self.scratch.x_sc.va,
            .n_rows = m_tokens,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = d0.k_cols,
            .rot_in = d0.rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = d0.col_off,
            .seed = abi.HIX2_SEED_COL,
        };
        try self.device.submitKernel(self.q, self.k.v5_fwht_quant, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null);

        const g_r = (d0.r_total + 63) / 64;
        if (m_tokens <= 4) {
            const dv_args = abi.Hix2V5GemvA8Args{
                .x_i8_va = self.scratch.x_i8.va,
                .x_sc_va = self.scratch.x_sc.va,
                .desc_va = vh.descs.va,
                .router_ids_va = 0,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .out_stride = out_stride,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .use_slc = 1,
            };
            try self.device.submitKernel(self.q, self.k.v5_gemv_a8, .{ g_r, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null);
        } else {
            const mm_args = abi.Hix2V5GemmA8Args{
                .x_i8_va = self.scratch.x_i8.va,
                .x_sc_va = self.scratch.x_sc.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = vh.descs.va,
                .out_va = out_va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = out_stride,
                .expert_mod = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .pad = 0,
            };
            try self.device.submitKernel(self.q, self.k.v5_gemm_a8, .{ (m_tokens + 31) / 32, (g_r + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null);
        }

        if (d0.rot_out > 1) {
            if (out_stride == d0.r_total or m_tokens == 1) {
                const tiles_out = m_tokens * (d0.r_total >> 7);
                const u_args = abi.Hix2UnrotOut128Args{
                    .in_va = out_va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_cols = d0.r_total,
                    .row_off = d0.row_off,
                    .seed = abi.HIX2_SEED_ROW,
                    .is_f32 = if (out_f32) 1 else 0,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null);
            } else {
                const elem_bytes: u64 = if (out_f32) 4 else 2;
                const tiles_row = d0.r_total >> 7;
                for (0..m_tokens) |t| {
                    const row_va = out_va + @as(u64, t) * @as(u64, out_stride) * elem_bytes;
                    const u_args = abi.Hix2UnrotOut128Args{
                        .in_va = row_va,
                        .out_va = row_va,
                        .m_tokens = 1,
                        .n_cols = d0.r_total,
                        .row_off = d0.row_off,
                        .seed = abi.HIX2_SEED_ROW,
                        .is_f32 = if (out_f32) 1 else 0,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (tiles_row + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null);
                }
            }
        }
    }

    fn submitHcSublayerIn(self: *Qwen4Engine, hc: LayerHcWeights, m: u32) !void {
        const mc = &self.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const R_hc: u32 = mc.hc_lowrank;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));

        const na = abi.Hix2Qwen4HcNormArgs{
            .x_va = self.scratch.s.va,
            .weight_va = hc.norm.va,
            .out_va = self.scratch.s_hat.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .eps = mc.rms_norm_eps,
        };
        try self.device.submitKernel(self.q, self.k.hc_norm, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null);
        try self.submitDense(self.scratch.s_hat.va, hc.down.va, self.scratch.hc_u.va, m, R_hc, HCH);

        const sda = abi.Hix2Qwen4HcSiluDivArgs{
            .x_io_va = self.scratch.hc_u.va,
            .m_tokens = m,
            .dim = R_hc,
            .inv_scale = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernel(self.q, self.k.hc_silu_div, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sda), null);
        try self.submitDense(self.scratch.hc_u.va, hc.up.va, self.scratch.hc_g.va, m, HCH, R_hc);
        try self.submitDense(self.scratch.s_hat.va, hc.inj.va, self.scratch.hc_inj.va, m, HC, HCH);

        const gma = abi.Hix2Qwen4HcGateMixArgs{
            .s_hat_va = self.scratch.s_hat.va,
            .g_logits_va = self.scratch.hc_g.va,
            .out_va = self.scratch.blk_in.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = inv_hc,
        };
        try self.device.submitKernel(self.q, self.k.hc_gate_mix, .{ m, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gma), null);
    }

    /// Runs `[pos_start .. pos_start + tokens.len]` through all Qwen4 layers for `sl`.
    /// Assumes `sl.history.items` already contains `0 .. pos_start + tokens.len`.
    pub fn forwardChunk(
        self: *Qwen4Engine,
        sl: *const Qwen4SeqSlot,
        tokens: []const u32,
        pos_start: u32,
        do_sample: bool,
        sampling: api.SamplingParams,
    ) !u32 {
        const mc = &self.w.mc;
        const m: u32 = @intCast(tokens.len);
        if (m == 0 or m > self.cfg.max_chunk) return error.InvalidChunkSize;

        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const R_hc: u32 = mc.hc_lowrank;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
        const h_k: u32 = mc.linear_num_key_heads;
        const d_k: u32 = mc.linear_key_head_dim;
        const h_v: u32 = mc.linear_num_value_heads;
        const d_v: u32 = mc.linear_value_head_dim;
        const c_gdn: u32 = 2 * h_k * d_k + h_v * d_v;
        const vdim: u32 = h_v * d_v;
        const h_q: u32 = mc.num_attention_heads;
        const h_kv: u32 = mc.num_key_value_heads;
        const D: u32 = mc.head_dim;
        const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
        const i_h: u32 = mc.indexer_n_heads;
        const i_d: u32 = mc.indexer_head_dim;
        const i_comp: u32 = mc.indexer_compress_ratio;
        const max_sel: u32 = @max(@as(u32, 1), mc.indexer_budget / i_comp);
        const top_k: u32 = mc.num_experts_per_tok;
        const n_exp: u32 = mc.n_routed_experts;
        const inter: u32 = mc.intermediate_size;
        const sh_inter: u32 = mc.shared_expert_intermediate_size;
        const vocab_size: u32 = mc.vocab_size;
        const seq_len_total: u32 = pos_start + m;
        const ng_eos: u32 = self.w.mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;
        const q_scale_gdn: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d_k))));
        const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
        const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));

        try self.scratch_arena.copyIn(self.device, self.scratch.tok_ids, std.mem.sliceAsBytes(tokens));

        // PLE n-gram embeddings for every PLE layer of this chunk are gathered on the host and
        // uploaded in one copy into per-layer `ple_e` slices BEFORE any kernel is queued: the
        // queue is idle here (the previous forwardChunk ended on a signal wait), so the BAR write
        // cannot race a kernel still reading `ple_e`, and the 40-layer submit loop below never
        // stops for host I/O.
        const ple_dim: usize = mc.ple_embed_dim;
        const ple_e_stride: usize = pleEStrideBytes(m, ple_dim);
        if (self.w.num_ple_layers > 0) {
            const rid_stride: usize = @as(usize, m) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
            var n_disk: usize = 0;
            for (self.w.layers) |*lw| {
                const pw = if (lw.ple) |*p| p else continue;
                const n_ng_heads: usize = pw.ngram_offsets.len;
                const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m) * n_ng_heads];
                const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. @as(usize, m) * ple_dim];
                try ngram.computeNgramRowIdsFromHistory(
                    sl.history.items,
                    pos_start,
                    m,
                    ng_eos,
                    mc.ngram_size,
                    mc.heads_per_ngram,
                    pw.layer_multipliers,
                    pw.ngram_vocab_sizes,
                    pw.ngram_offsets,
                    rids_slice,
                );
                switch (pw.ngram_backing) {
                    .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                    .disk => |descs| {
                        self.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                        n_disk += 1;
                    },
                }
            }
            if (n_disk > 0) try self.disk_ple_reader.?.gatherManyToF16(self.disk_ple_jobs[0..n_disk]);
            const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + @as(usize, m) * ple_dim * 2;
            try self.scratch_arena.copyIn(self.device, self.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
        }

        const em_args = abi.Hix2Qwen4EmbedInt8Args{
            .tok_ids_va = self.scratch.tok_ids.va,
            .row_i8_va = self.w.embed_row_i8.va,
            .row_scale_va = self.w.embed_row_scale.va,
            .out_f16_va = self.scratch.x.va,
            .m_tokens = m,
            .hidden_size = H,
            .vocab_size = vocab_size,
            .pad = 0,
        };
        try self.device.submitKernel(self.q, self.k.embed_int8, .{ m, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null);

        const exp_args = abi.Hix2Qwen4HcExpandArgs{
            .x_va = self.scratch.x.va,
            .out_va = self.scratch.s.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .pad = 0,
        };
        try self.device.submitKernel(self.q, self.k.hc_expand, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&exp_args), null);

        for (self.w.layers) |*lw| {
            // 1. Optional PLE
            if (lw.ple) |*pw| {
                const ple_e_va: u64 = self.scratch.ple_e.va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
                try self.submitDense(ple_e_va, pw.key_proj.va, self.scratch.ple_key.va, m, HCH, mc.ple_embed_dim);
                try self.submitDense(ple_e_va, pw.value_proj.va, self.scratch.ple_val.va, m, H, mc.ple_embed_dim);

                const pga = abi.Hix2Qwen4PleGateArgs{
                    .h_in_va = self.scratch.s.va,
                    .key_va = self.scratch.ple_key.va,
                    .value_va = self.scratch.ple_val.va,
                    .norm_key_w_va = pw.norm_key.va,
                    .norm_query_w_va = pw.norm_query.va,
                    .norm_conv_w_va = pw.norm_conv.va,
                    .gated_out_va = self.scratch.ple_gated.va,
                    .conv_in_out_va = self.scratch.ple_conv_in.va,
                    .m_tokens = m,
                    .hidden_size = H,
                    .hc_count = HC,
                    .eps = mc.rms_norm_eps,
                };
                try self.device.submitKernel(self.q, self.k.ple_gate, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pga), null);

                const pca = abi.Hix2Qwen4PleConvAddArgs{
                    .h_io_va = self.scratch.s.va,
                    .gated_va = self.scratch.ple_gated.va,
                    .conv_in_va = self.scratch.ple_conv_in.va,
                    .conv_w_va = pw.conv1d.va,
                    .conv_state_io_va = sl.ple_conv_state[lw.ple_idx].va,
                    .m_tokens = m,
                    .total_dim = HCH,
                    .kernel_size = mc.ple_conv_kernel_size,
                    .dilation = @max(@as(u32, 1), mc.ngram_size),
                    .update_state = 1,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.ple_conv_add, .{ HCH / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca), null);
            }

            // 2. Attention mHC input -> GDN or QSA -> mHC combine
            try self.submitHcSublayerIn(lw.attn_hc, m);

            switch (lw.attn) {
                .gdn => |*gw| {
                    try self.submitV5Dense(self.scratch.blk_in.va, gw.qkv, self.scratch.gdn_qkv.va, m, c_gdn, false);
                    try self.submitV5Dense(self.scratch.blk_in.va, gw.z, self.scratch.gdn_z.va, m, vdim, false);
                    try self.submitDense(self.scratch.blk_in.va, gw.in_proj_a.va, self.scratch.gdn_a.va, m, h_v, H);
                    try self.submitDense(self.scratch.blk_in.va, gw.in_proj_b.va, self.scratch.gdn_b.va, m, h_v, H);

                    const gca = abi.Hix2Qwen4GdnConvSiluArgs{
                        .qkv_io_va = self.scratch.gdn_qkv.va,
                        .conv_w_va = gw.conv1d.va,
                        .conv_state_io_va = sl.gdn_conv_state[lw.sub_idx].va,
                        .m_tokens = m,
                        .channels = c_gdn,
                        .kernel_size = mc.linear_conv_kernel_dim,
                        .update_state = 1,
                    };
                    try self.device.submitKernel(self.q, self.k.gdn_conv_silu, .{ c_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null);

                    const gsa = abi.Hix2Qwen4GdnStepArgs{
                        .qkv_va = self.scratch.gdn_qkv.va,
                        .z_va = self.scratch.gdn_z.va,
                        .a_va = self.scratch.gdn_a.va,
                        .b_va = self.scratch.gdn_b.va,
                        .a_log_va = gw.a_log.va,
                        .dt_bias_va = gw.dt_bias.va,
                        .norm_w_va = gw.norm.va,
                        .state_io_va = sl.gdn_rec_state[lw.sub_idx].va,
                        .out_va = self.scratch.gdn_out.va,
                        .m_tokens = m,
                        .num_k_heads = h_k,
                        .num_v_heads = h_v,
                        .head_dim = d_v,
                        .update_state = 1,
                        .output_gate_type = @intFromEnum(mc.output_gate_type),
                        .eps = mc.rms_norm_eps,
                        .q_scale = q_scale_gdn,
                    };
                    try self.device.submitKernel(self.q, self.k.gdn_step, .{ h_v, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gsa), null);
                    try self.submitV5Dense(self.scratch.gdn_out.va, gw.out, self.scratch.sub_out.va, m, H, false);
                },
                .qsa => |*qw| {
                    try self.submitV5Dense(self.scratch.blk_in.va, qw.q, self.scratch.qsa_q_gate.va, m, h_q * 2 * D, false);
                    try self.submitV5Dense(self.scratch.blk_in.va, qw.k, self.scratch.qsa_k.va, m, h_kv * D, false);
                    try self.submitV5Dense(self.scratch.blk_in.va, qw.v, self.scratch.qsa_v.va, m, h_kv * D, false);
                    try self.submitDense(self.scratch.blk_in.va, qw.idx_qk.va, self.scratch.qsa_idx_qk.va, m, (i_h + 1) * i_d, H);

                    const qpa = abi.Hix2Qwen4QsaPrepArgs{
                        .q_gate_va = self.scratch.qsa_q_gate.va,
                        .k_va = self.scratch.qsa_k.va,
                        .v_va = self.scratch.qsa_v.va,
                        .q_norm_w_va = qw.q_norm.va,
                        .k_norm_w_va = qw.k_norm.va,
                        .q_out_va = self.scratch.qsa_q.va,
                        .gate_out_va = self.scratch.qsa_gate.va,
                        .kv_pool_va = sl.qsa_kv_pool[lw.sub_idx].va,
                        .block_table_va = self.block_table.va,
                        .m_tokens = m,
                        .pos_start = pos_start,
                        .num_q_heads = h_q,
                        .num_kv_heads = h_kv,
                        .head_dim = D,
                        .rotary_dim = rot_dim,
                        .block_size = 16,
                        .rope_theta = mc.rope_theta,
                        .eps = mc.rms_norm_eps,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.qsa_prep, .{ m, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null);

                    const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
                        .qk_idx_va = self.scratch.qsa_idx_qk.va,
                        .q_ln_w_va = qw.idx_q_ln.va,
                        .k_ln_w_va = qw.idx_k_ln.va,
                        .q_out_va = self.scratch.qsa_idx_q.va,
                        .k_raw_ring_va = sl.qsa_idx_k_ring[lw.sub_idx].va,
                        .k_comp_va = sl.qsa_idx_k_comp[lw.sub_idx].va,
                        .m_tokens = m,
                        .pos_start = pos_start,
                        .idx_n_heads = i_h,
                        .idx_head_dim = i_d,
                        .compress_ratio = i_comp,
                        .rotary_dim = rot_dim,
                        .rope_theta = mc.rope_theta,
                        .eps = mc.rms_norm_eps,
                    };
                    try self.device.submitKernel(self.q, self.k.qsa_idx_prep, .{ m, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null);
                    try self.device.submitKernel(self.q, self.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null);

                    const use_sparse: u32 = if (seq_len_total > mc.indexer_budget) 1 else 0;
                    if (use_sparse != 0) {
                        const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                            .q_idx_va = self.scratch.qsa_idx_q.va,
                            .k_comp_va = sl.qsa_idx_k_comp[lw.sub_idx].va,
                            .scores_scratch_va = self.scratch.qsa_scores.va,
                            .sel_blocks_va = self.scratch.qsa_sel_blocks.va,
                            .sel_counts_va = self.scratch.qsa_sel_counts.va,
                            .m_tokens = m,
                            .pos_start = pos_start,
                            .seq_len_total = seq_len_total,
                            .idx_n_heads = i_h,
                            .idx_head_dim = i_d,
                            .compress_ratio = i_comp,
                            .max_sel_blocks = max_sel,
                            .idx_scale = idx_scale_qsa,
                        };
                        try self.device.submitKernel(self.q, self.k.qsa_idx_topk, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null);
                    }

                    const qaa = abi.Hix2Qwen4QsaAttnArgs{
                        .q_va = self.scratch.qsa_q.va,
                        .gate_va = self.scratch.qsa_gate.va,
                        .kv_pool_va = sl.qsa_kv_pool[lw.sub_idx].va,
                        .block_table_va = self.block_table.va,
                        .sel_blocks_va = if (use_sparse != 0) self.scratch.qsa_sel_blocks.va else 0,
                        .sel_counts_va = if (use_sparse != 0) self.scratch.qsa_sel_counts.va else 0,
                        .out_va = self.scratch.qsa_attn_out.va,
                        .m_tokens = m,
                        .pos_start = pos_start,
                        .seq_len_total = seq_len_total,
                        .num_q_heads = h_q,
                        .num_kv_heads = h_kv,
                        .head_dim = D,
                        .block_size = 16,
                        .compress_ratio = i_comp,
                        .max_sel_blocks = max_sel,
                        .use_sparse = use_sparse,
                        .attn_scale = attn_scale_qsa,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.qsa_attn, .{ m, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qaa), null);
                    try self.submitV5Dense(self.scratch.qsa_attn_out.va, qw.o, self.scratch.sub_out.va, m, H, false);
                },
            }

            const attn_ca = abi.Hix2Qwen4HcCombineArgs{
                .s_io_va = self.scratch.s.va,
                .sublayer_out_va = self.scratch.sub_out.va,
                .inj_logits_va = self.scratch.hc_inj.va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try self.device.submitKernel(self.q, self.k.hc_combine, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&attn_ca), null);

            // 3. MoE mHC input -> Routed MoE + Shared Expert -> mHC combine
            try self.submitHcSublayerIn(lw.mlp_hc, m);

            const pairs: u32 = m * top_k;
            const ra = abi.Hix2Qwen4RouterTopk8Args{
                .x_va = self.scratch.blk_in.va,
                .gate_w_va = lw.moe.gate.va,
                .out_ids_va = self.scratch.rids.va,
                .out_weights_va = self.scratch.rwts.va,
                .m_tokens = m,
                .hidden_size = H,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                .pad = 0,
            };
            try self.device.submitKernel(self.q, self.k.router_topk8, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null);

            const pair_q = lw.moe.w13.needs_pair_quant;
            const w13_x_src_div: u32 = if (pair_q) 1 else top_k;
            const fw13 = abi.Hix2FwhtQuantI8Args{
                .x_va = self.scratch.blk_in.va,
                .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
                .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
                .router_ids_va = if (pair_q) self.scratch.rids.va else 0,
                .out_i8_va = self.scratch.x_i8.va,
                .out_sc_va = self.scratch.x_sc.va,
                .n_rows = if (pair_q) pairs else m,
                .x_src_div = if (pair_q) top_k else 1,
                .expert_mod = if (pair_q) n_exp else 1,
                .k_cols = H,
                .rot_in = lw.moe.w13.desc0.rot_in,
                .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
                .gate_cap = 0.0,
                .up_cap = 0.0,
                .col_off = lw.moe.w13.desc0.col_off,
                .seed = abi.HIX2_SEED_COL,
            };
            try self.device.submitKernel(self.q, self.k.v5_fwht_quant, .{ if (pair_q) pairs else m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null);

            const gr13: u32 = (2 * inter + 63) / 64;
            const gr2: u32 = (H + 63) / 64;
            if (m == 1) {
                const gv13 = abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .desc_va = lw.moe.w13.descs.va,
                    .router_ids_va = self.scratch.rids.va,
                    .out_va = self.scratch.gu.va,
                    .m_tokens = pairs,
                    .out_stride = 2 * inter,
                    .expert_mod = n_exp,
                    .x_src_div = w13_x_src_div,
                    .out_f32 = 0,
                    .use_slc = 1,
                };
                try self.device.submitKernel(self.q, self.k.v5_gemv_a8, .{ gr13, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv13), null);

                if (lw.moe.w13.desc0.rot_out > 1) {
                    const ur13 = abi.Hix2UnrotOut128Args{
                        .in_va = self.scratch.gu.va,
                        .out_va = self.scratch.gu.va,
                        .m_tokens = pairs,
                        .n_cols = 2 * inter,
                        .row_off = lw.moe.w13.desc0.row_off,
                        .seed = abi.HIX2_SEED_ROW,
                        .is_f32 = 0,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (pairs * ((2 * inter) >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur13), null);
                }

                const fw2 = abi.Hix2FwhtQuantI8Args{
                    .x_va = self.scratch.gu.va,
                    .inv_col_scale_va = 0,
                    .experts_desc_va = lw.moe.w2.descs.va,
                    .router_ids_va = self.scratch.rids.va,
                    .out_i8_va = self.scratch.x_i8.va,
                    .out_sc_va = self.scratch.x_sc.va,
                    .n_rows = pairs,
                    .x_src_div = 1,
                    .expert_mod = n_exp,
                    .k_cols = inter,
                    .rot_in = lw.moe.w2.desc0.rot_in,
                    .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = lw.moe.w2.desc0.col_off,
                    .seed = abi.HIX2_SEED_COL,
                };
                try self.device.submitKernel(self.q, self.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null);

                const gv2 = abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .desc_va = lw.moe.w2.descs.va,
                    .router_ids_va = self.scratch.rids.va,
                    .out_va = self.scratch.r_out.va,
                    .m_tokens = pairs,
                    .out_stride = H,
                    .expert_mod = n_exp,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 1,
                };
                try self.device.submitKernel(self.q, self.k.v5_gemv_a8, .{ gr2, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv2), null);
            } else {
                const sa = abi.Hix2MoeSortTilesArgs{
                    .router_ids_va = self.scratch.rids.va,
                    .sorted_ids_va = self.scratch.srt.va,
                    .cta_info_va = self.scratch.cta.va,
                    .num_ctas_va = self.scratch.ncta.va,
                    .m_tokens = m,
                    .top_k = top_k,
                    .expert_mod = n_exp,
                    .tile_bm = 32,
                };
                // No host readback of num_ctas: the GEMMs launch the static upper bound and every
                // CTA with bx >= *num_ctas (read on device after the AQL barrier) exits at once.
                try self.device.submitKernel(self.q, self.k.moe_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null);
                const moe_grid_x: u32 = moeMaxCtas(pairs, n_exp, 32);

                const mm1 = abi.Hix2V5GemmA8Args{
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .sorted_ids_va = self.scratch.srt.va,
                    .cta_info_va = self.scratch.cta.va,
                    .num_ctas_va = self.scratch.ncta.va,
                    .descs_va = lw.moe.w13.descs.va,
                    .out_va = self.scratch.gu.va,
                    .pairs = pairs,
                    .x_src_div = w13_x_src_div,
                    .out_stride = 2 * inter,
                    .expert_mod = n_exp,
                    .out_f32 = 0,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_gemm_a8, .{ moe_grid_x, (gr13 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null);

                if (lw.moe.w13.desc0.rot_out > 1) {
                    const ur13 = abi.Hix2UnrotOut128Args{
                        .in_va = self.scratch.gu.va,
                        .out_va = self.scratch.gu.va,
                        .m_tokens = pairs,
                        .n_cols = 2 * inter,
                        .row_off = lw.moe.w13.desc0.row_off,
                        .seed = abi.HIX2_SEED_ROW,
                        .is_f32 = 0,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (pairs * ((2 * inter) >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur13), null);
                }

                const fw2 = abi.Hix2FwhtQuantI8Args{
                    .x_va = self.scratch.gu.va,
                    .inv_col_scale_va = 0,
                    .experts_desc_va = lw.moe.w2.descs.va,
                    .router_ids_va = self.scratch.rids.va,
                    .out_i8_va = self.scratch.x_i8.va,
                    .out_sc_va = self.scratch.x_sc.va,
                    .n_rows = pairs,
                    .x_src_div = 1,
                    .expert_mod = n_exp,
                    .k_cols = inter,
                    .rot_in = lw.moe.w2.desc0.rot_in,
                    .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = lw.moe.w2.desc0.col_off,
                    .seed = abi.HIX2_SEED_COL,
                };
                try self.device.submitKernel(self.q, self.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null);

                const mm2 = abi.Hix2V5GemmA8Args{
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .sorted_ids_va = self.scratch.srt.va,
                    .cta_info_va = self.scratch.cta.va,
                    .num_ctas_va = self.scratch.ncta.va,
                    .descs_va = lw.moe.w2.descs.va,
                    .out_va = self.scratch.r_out.va,
                    .pairs = pairs,
                    .x_src_div = 1,
                    .out_stride = H,
                    .expert_mod = n_exp,
                    .out_f32 = 0,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_gemm_a8, .{ moe_grid_x, (gr2 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null);
            }

            if (lw.moe.w2.desc0.rot_out > 1) {
                const ur2 = abi.Hix2UnrotOut128Args{
                    .in_va = self.scratch.r_out.va,
                    .out_va = self.scratch.r_out.va,
                    .m_tokens = pairs,
                    .n_cols = H,
                    .row_off = lw.moe.w2.desc0.row_off,
                    .seed = abi.HIX2_SEED_ROW,
                    .is_f32 = 0,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null);
            }

            // Shared expert: strided gate + up into sh_gu -> SWIGLU_PLAIN fwht_quant -> sh_down
            try self.submitV5Dense(self.scratch.blk_in.va, lw.moe.sh_gate, self.scratch.sh_gu.va, m, 2 * sh_inter, false);
            try self.submitV5Dense(self.scratch.blk_in.va, lw.moe.sh_up, self.scratch.sh_gu.va + @as(u64, sh_inter) * 2, m, 2 * sh_inter, false);

            const fw_sh = abi.Hix2FwhtQuantI8Args{
                .x_va = self.scratch.sh_gu.va,
                .inv_col_scale_va = lw.moe.sh_down.desc0.inv_col_scale_va,
                .experts_desc_va = 0,
                .router_ids_va = 0,
                .out_i8_va = self.scratch.x_i8.va,
                .out_sc_va = self.scratch.x_sc.va,
                .n_rows = m,
                .x_src_div = 1,
                .expert_mod = 1,
                .k_cols = sh_inter,
                .rot_in = lw.moe.sh_down.desc0.rot_in,
                .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                .gate_cap = 0.0,
                .up_cap = 0.0,
                .col_off = lw.moe.sh_down.desc0.col_off,
                .seed = abi.HIX2_SEED_COL,
            };
            try self.device.submitKernel(self.q, self.k.v5_fwht_quant, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_sh), null);

            const gr_sh_dn = (H + 63) / 64;
            if (m <= 4) {
                const sd_gv = abi.Hix2V5GemvA8Args{
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .desc_va = lw.moe.sh_down.descs.va,
                    .router_ids_va = 0,
                    .out_va = self.scratch.sh_out.va,
                    .m_tokens = m,
                    .out_stride = H,
                    .expert_mod = 1,
                    .x_src_div = 1,
                    .out_f32 = 0,
                    .use_slc = 1,
                };
                try self.device.submitKernel(self.q, self.k.v5_gemv_a8, .{ gr_sh_dn, (m + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&sd_gv), null);
            } else {
                const sd_mm = abi.Hix2V5GemmA8Args{
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .sorted_ids_va = 0,
                    .cta_info_va = 0,
                    .num_ctas_va = 0,
                    .descs_va = lw.moe.sh_down.descs.va,
                    .out_va = self.scratch.sh_out.va,
                    .pairs = m,
                    .x_src_div = 1,
                    .out_stride = H,
                    .expert_mod = 1,
                    .out_f32 = 0,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_gemm_a8, .{ (m + 31) / 32, (gr_sh_dn + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sd_mm), null);
            }
            if (lw.moe.sh_down.desc0.rot_out > 1) {
                const u_sh = abi.Hix2UnrotOut128Args{
                    .in_va = self.scratch.sh_out.va,
                    .out_va = self.scratch.sh_out.va,
                    .m_tokens = m,
                    .n_cols = H,
                    .row_off = lw.moe.sh_down.desc0.row_off,
                    .seed = abi.HIX2_SEED_ROW,
                    .is_f32 = 0,
                    .pad = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (m * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_sh), null);
            }

            const mca = abi.Hix2Qwen4MoeCombineArgs{
                .x_va = self.scratch.blk_in.va,
                .routed_outs_va = self.scratch.r_out.va,
                .shared_out_va = self.scratch.sh_out.va,
                .shared_gate_w_va = lw.moe.sh_gate_w.va,
                .router_wts_va = self.scratch.rwts.va,
                .out_va = self.scratch.sub_out.va,
                .m_tokens = m,
                .hidden_size = H,
                .top_k = top_k,
                .pad = 0,
            };
            try self.device.submitKernel(self.q, self.k.moe_combine, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca), null);

            const mlp_ca = abi.Hix2Qwen4HcCombineArgs{
                .s_io_va = self.scratch.s.va,
                .sublayer_out_va = self.scratch.sub_out.va,
                .inj_logits_va = self.scratch.hc_inj.va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try self.device.submitKernel(self.q, self.k.hc_combine, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mlp_ca), null);
        }

        if (!do_sample) {
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
            return 0;
        }

        // Final hyper-connection mixer on last token -> lm_head -> sample_logits
        const last_s_va: u64 = self.scratch.s.va + @as(u64, m - 1) * @as(u64, HCH) * 2;
        const f_na = abi.Hix2Qwen4HcNormArgs{
            .x_va = last_s_va,
            .weight_va = self.w.final_hc_norm.va,
            .out_va = self.scratch.s_hat.va,
            .m_tokens = 1,
            .hidden_size = H,
            .hc_count = HC,
            .eps = mc.rms_norm_eps,
        };
        try self.device.submitKernel(self.q, self.k.hc_norm, .{ 1, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null);
        try self.submitDense(self.scratch.s_hat.va, self.w.final_hc_down.va, self.scratch.hc_u.va, 1, R_hc, HCH);
        const f_sda = abi.Hix2Qwen4HcSiluDivArgs{
            .x_io_va = self.scratch.hc_u.va,
            .m_tokens = 1,
            .dim = R_hc,
            .inv_scale = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernel(self.q, self.k.hc_silu_div, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_sda), null);
        try self.submitDense(self.scratch.hc_u.va, self.w.final_hc_up.va, self.scratch.hc_g.va, 1, HCH, R_hc);
        const f_gma = abi.Hix2Qwen4HcGateMixArgs{
            .s_hat_va = self.scratch.s_hat.va,
            .g_logits_va = self.scratch.hc_g.va,
            .out_va = self.scratch.final_h.va,
            .m_tokens = 1,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = inv_hc,
        };
        try self.device.submitKernel(self.q, self.k.hc_gate_mix, .{ 1, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_gma), null);

        try self.submitV5Dense(self.scratch.final_h.va, self.w.lm_head, self.scratch.logits.va, 1, vocab_size, true);

        if (sampling.temperature > 0.0) {
            const sm_args = abi.Hix2SampleLogitsArgs{
                .logits_va = self.scratch.logits.va,
                .out_tok_va = self.scratch.out_tok.va,
                .vocab_size = vocab_size,
                .top_k = sampling.top_k,
                .softcap = mc.final_logit_softcapping,
                .temperature = sampling.temperature,
                .top_p = sampling.top_p,
                .rand_u01 = util.sampling.randU01FromSeed(sampling.seed, sl.generated_count),
            };
            try self.device.submitKernel(self.q, self.k.sample_logits, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sm_args), self.sig);
        } else {
            const am_args = abi.Hix2SoftcapArgmaxArgs{
                .logits_va = self.scratch.logits.va,
                .out_tok_va = self.scratch.out_tok.va,
                .vocab_size = vocab_size,
                .softcap = mc.final_logit_softcapping,
            };
            try self.device.submitKernel(self.q, self.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), self.sig);
        }
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);

        var out_tok_host: [1]u32 = undefined;
        try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(&out_tok_host), self.scratch.out_tok);
        return out_tok_host[0];
    }

    pub fn enqueue(
        self: *Qwen4Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        // io_uring_http frees `images` ONLY on enqueue error; reject non-empty images cleanly.
        if (images.len > 0) return error.VisionNotSupportedYet;
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;

        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);

        const req_id = self.next_req_id;
        self.next_req_id += 1;
        try self.waiting.append(self.allocator, .{
            .req_id = req_id,
            .prompt_tokens = copy,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        return req_id;
    }

    pub fn cancelRequest(self: *Qwen4Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.deltas.append(self.allocator, .{
                    .req_id = req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = "cancelled",
                    .prompt_tokens = sl.prompt_len,
                    .completion_tokens = sl.generated_count,
                }) catch {};
                sl.in_use = false;
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        return false;
    }

    fn admitWaiting(self: *Qwen4Engine) !void {
        while (self.waiting.items.len > 0) {
            var free_slot: ?*Qwen4SeqSlot = null;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    free_slot = sl;
                    break;
                }
            }
            const sl = free_slot orelse break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);

            try self.zeroSlotState(sl);
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = 0;
            sl.generated_count = 0;
        }
    }

    pub fn step(self: *Qwen4Engine) !bool {
        try self.admitWaiting();
        var did_work = false;
        for (self.slots) |*sl| {
            if (!sl.in_use) continue;
            did_work = true;

            if (sl.processed_pos < sl.prompt_len) {
                const rem = sl.prompt_len - sl.processed_pos;
                const chunk_len = @min(@as(usize, self.cfg.max_chunk), rem);
                const is_last = (sl.processed_pos + chunk_len == sl.prompt_len);
                const want_tok = is_last and sl.sampling.max_tokens > 0;
                const tok = try self.forwardChunk(
                    sl,
                    sl.history.items[sl.processed_pos .. sl.processed_pos + chunk_len],
                    @intCast(sl.processed_pos),
                    want_tok,
                    sl.sampling,
                );
                sl.processed_pos += chunk_len;
                self.total_prefill_tokens_computed += chunk_len;

                if (is_last) {
                    if (sl.sampling.max_tokens == 0) {
                        try self.deltas.append(self.allocator, .{
                            .req_id = sl.req_id,
                            .token_id = 0,
                            .finished = true,
                            .finish_reason = "length",
                            .prompt_tokens = sl.prompt_len,
                            .completion_tokens = 0,
                        });
                        sl.in_use = false;
                        self.total_requests_completed += 1;
                    } else {
                        try self.recordGeneratedToken(sl, tok);
                    }
                }
            } else {
                const last_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
                const tok = try self.forwardChunk(sl, last_tok, @intCast(sl.processed_pos), true, sl.sampling);
                sl.processed_pos += 1;
                self.total_decode_steps += 1;
                try self.recordGeneratedToken(sl, tok);
            }
        }
        return did_work;
    }

    fn recordGeneratedToken(self: *Qwen4Engine, sl: *Qwen4SeqSlot, tok: u32) !void {
        sl.generated_count += 1;
        const hit_eos = self.isEosToken(sl.eos_token_id, tok);
        const hit_len = sl.generated_count >= sl.sampling.max_tokens or (sl.history.items.len + 1) >= self.cfg.max_seq_len;
        const finished = hit_eos or hit_len;
        const reason: []const u8 = if (hit_eos) "stop" else if (hit_len) "length" else "";

        if (!finished) {
            try sl.history.append(self.allocator, tok);
        }
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
        });
        if (finished) {
            sl.in_use = false;
            self.total_requests_completed += 1;
        }
    }

    pub fn takeDeltas(self: *Qwen4Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.alloc(backend_mod.TokenDelta, self.deltas.items.len);
        @memcpy(slice, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Qwen4Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn snapshotMetrics(self: *const Qwen4Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    pub fn modelInfo(self: *const Qwen4Engine) backend_mod.ModelInfo {
        return .{
            .arch = .qwen4_moe,
            .quant_format = .hi2_v5_0,
            .chat_template = .chatml,
            .vocab_size = self.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = self.w.is_real_weights,
            .eos_token_ids = self.default_eos_ids,
            .eos_token_count = self.default_eos_count,
        };
    }

    fn vtableEnqueue(
        ptr: *anyopaque,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) anyerror!u64 {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.enqueue(prompt_tokens, images, sampling, eos_token_id);
    }

    fn vtableCancelRequest(ptr: *anyopaque, req_id: u64) bool {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.cancelRequest(req_id);
    }

    fn vtableStep(ptr: *anyopaque) anyerror!bool {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.step();
    }

    fn vtableTakeDeltas(ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]backend_mod.TokenDelta {
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.takeDeltas(allocator);
    }

    fn vtableHasActiveWork(ptr: *const anyopaque) bool {
        const self: *const Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.hasActiveWork();
    }

    fn vtableSnapshotMetrics(ptr: *const anyopaque) api.EngineMetricsSnapshot {
        const self: *const Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.snapshotMetrics();
    }

    fn vtableModelInfo(ptr: *const anyopaque) backend_mod.ModelInfo {
        const self: *const Qwen4Engine = @ptrCast(@alignCast(ptr));
        return self.modelInfo();
    }

    fn vtableClearRadixCache(ptr: *anyopaque) void {
        _ = ptr;
    }

    const BACKEND_VTABLE = backend_mod.EngineBackend.VTable{
        .enqueue = vtableEnqueue,
        .cancelRequest = vtableCancelRequest,
        .step = vtableStep,
        .takeDeltas = vtableTakeDeltas,
        .hasActiveWork = vtableHasActiveWork,
        .snapshotMetrics = vtableSnapshotMetrics,
        .modelInfo = vtableModelInfo,
        .clearRadixCache = vtableClearRadixCache,
    };

    pub fn backend(self: *Qwen4Engine) backend_mod.EngineBackend {
        return .{ .ptr = self, .vtable = &BACKEND_VTABLE };
    }
};

// ---------------------------------------------------------------------------
// End-to-End GPU + Pack + HTTP Server Self-Test (`--test-qwen4-e2e`)
// ---------------------------------------------------------------------------

fn loopbackTcpExchange(allocator: std.mem.Allocator, port: u16, req_bytes: []const u8, expect_substr: []const u8) !void {
    const fd_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.SocketFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const sa = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
    try util.common.writeAllFd(fd, req_bytes);

    var resp = std.ArrayList(u8).empty;
    defer resp.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    var tries: usize = 0;
    while (tries < 4000) : (tries += 1) {
        const rrc = linux.read(fd, &tmp, tmp.len);
        if (linux.errno(rrc) != .SUCCESS) return error.ReadFailed;
        if (rrc == 0) break;
        try resp.appendSlice(allocator, tmp[0..rrc]);
    }
    if (std.mem.indexOf(u8, resp.items, expect_substr) == null) return error.AssertionFailed;
}

const Qwen4LoopbackCtx = struct {
    port: u16,
    served_model_name: []const u8,
    stop_flag: *std.atomic.Value(bool),
    err_flag: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    checks: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn qwen4LoopbackClientFn(ctx: *Qwen4LoopbackCtx) void {
    defer ctx.stop_flag.store(true, .release);
    const alloc = std.heap.page_allocator;

    loopbackTcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
        ctx.err_flag.store(1, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);

    loopbackTcpExchange(alloc, ctx.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", ctx.served_model_name) catch {
        ctx.err_flag.store(2, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);

    const chat_body = std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"{s}\",\"stream\":true,\"max_tokens\":4,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":\"Hello Qwen4\"}}]}}",
        .{ctx.served_model_name},
    ) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(chat_body);
    const chat_req = std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ chat_body.len, chat_body },
    ) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(chat_req);

    loopbackTcpExchange(alloc, ctx.port, chat_req, "data: [DONE]") catch {
        ctx.err_flag.store(4, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);
}

pub fn runQwen4ServerLoopbackCheck(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    tok: ?*const @import("../../loader/tokenizer.zig").BpeTokenizer,
    srv_cfg: io_uring_http.ServerConfig,
    out: anytype,
) !void {
    var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, eng.backend(), tok, srv_cfg);
    var srv_freed = false;
    errdefer if (!srv_freed) srv.deinit();

    const bound_port = srv.bound_port;
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Qwen4LoopbackCtx{
        .port = bound_port,
        .served_model_name = srv_cfg.served_model_name,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, qwen4LoopbackClientFn, .{&ctx});
    const run_res = srv.run(&stop_flag);
    stop_flag.store(true, .release);
    srv.deinit();
    srv_freed = true;
    thr.join();
    try run_res;

    if (ctx.err_flag.load(.acquire) != 0 or ctx.checks.load(.acquire) != 3) {
        try out.print("[FAIL] qwen4_server_loopback: err={d} checks={d}/3\n", .{ ctx.err_flag.load(.acquire), ctx.checks.load(.acquire) });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_server_loopback (port={d} checks=3/3 health+models+chat_sse_done)\n", .{bound_port});
}

pub fn runTestQwen4E2E(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try pack_qwen4.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_e2e");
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

    try pack_qwen4.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt = [_]u32{ 5, 19, 42, 7, 99 };
    var single_gen: [3]u32 = undefined;
    const logits_ram = blk: {
        var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-synth",
            .ple_storage = .ram,
        });
        defer eng.deinit();
        if (eng.w.ple_storage != .ram) return error.VerificationFailed;

        const vocab: usize = eng.w.mc.vocab_size;

        // 1. Single-shot prefill on slot 0 -> read FP32 logits + 3 greedy decode steps
        const sl0 = &eng.slots[0];
        try eng.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        const single_tok0 = try eng.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_single = try allocator.alloc(f32, vocab);
        errdefer allocator.free(logits_single);
        try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_single), eng.scratch.logits);

        single_gen[0] = single_tok0;
        try sl0.history.append(allocator, single_tok0);
        for (1..3) |step_i| {
            const t = try eng.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len], @intCast(5 + step_i - 1), true, .{});
            single_gen[step_i] = t;
            try sl0.history.append(allocator, t);
        }

        // 2. Chunked prefill (chunks [0..3] then [3..5]) on slot 1 -> compare logits + 3 decode steps
        const sl1 = &eng.slots[1];
        try eng.zeroSlotState(sl1);
        sl1.history.clearRetainingCapacity();
        try sl1.history.appendSlice(allocator, &prompt);
        _ = try eng.forwardChunk(sl1, prompt[0..3], 0, false, .{});
        const chunk_tok0 = try eng.forwardChunk(sl1, prompt[3..5], 3, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_chunked = try allocator.alloc(f32, vocab);
        defer allocator.free(logits_chunked);
        try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_chunked), eng.scratch.logits);

        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (logits_single, logits_chunked) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                try out.print("[FAIL] qwen4_e2e_logits: non-finite logit observed\n", .{});
                return error.VerificationFailed;
            }
            const da = @as(f64, a) - @as(f64, b);
            num += da * da;
            den += @as(f64, a) * @as(f64, a);
        }
        const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
        if (!(rel_l2 <= 5e-3) or !std.math.isFinite(rel_l2) or !(den > 0.0)) {
            try out.print("[FAIL] qwen4_e2e_chunked_vs_single: rel_l2={e:.3} den={e:.3}\n", .{ rel_l2, den });
            return error.VerificationFailed;
        }

        var chunk_gen: [3]u32 = undefined;
        chunk_gen[0] = chunk_tok0;
        try sl1.history.append(allocator, chunk_tok0);
        for (1..3) |step_i| {
            const t = try eng.forwardChunk(sl1, sl1.history.items[sl1.history.items.len - 1 .. sl1.history.items.len], @intCast(5 + step_i - 1), true, .{});
            chunk_gen[step_i] = t;
            try sl1.history.append(allocator, t);
        }
        sl0.history.clearRetainingCapacity();
        sl1.history.clearRetainingCapacity();

        // 3. EngineBackend enqueue/step/takeDeltas check
        const req_id = try eng.backend().enqueue(&prompt, &.{}, .{ .max_tokens = 3, .temperature = 0.0 }, null);
        var sched_gen = std.ArrayList(u32).empty;
        defer sched_gen.deinit(allocator);
        var loops: usize = 0;
        while (eng.backend().hasActiveWork() and loops < 32) : (loops += 1) {
            _ = try eng.backend().step();
            const ds = try eng.backend().takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == req_id) try sched_gen.append(allocator, d.token_id);
            }
        }
        if (sched_gen.items.len == 0 or sched_gen.items[0] != single_gen[0]) {
            try out.print("[FAIL] qwen4_e2e_backend: unexpected generated tokens\n", .{});
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] qwen4_e2e_forward (4L synth, chunk3+2 vs single5 rel_l2={e:.3}, single={d},{d},{d}, chunk={d},{d},{d})\n",
            .{ rel_l2, single_gen[0], single_gen[1], single_gen[2], chunk_gen[0], chunk_gen[1], chunk_gen[2] },
        );

        // 4. HTTP loopback SSE check through EngineBackend
        const srv_cfg = io_uring_http.ServerConfig{
            .served_model_name = "qwen4-e2e-synth",
            .chat_template = .chatml,
            .default_eos_id = eng.w.mc.eos_token_id,
        };
        try runQwen4ServerLoopbackCheck(allocator, eng, null, srv_cfg, out);
        break :blk logits_single;
    };
    defer allocator.free(logits_ram);

    // 5. Verify disk PLE mode matches RAM PLE mode identically on synthetic 4L pack
    {
        var eng_disk = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-e2e-synth",
            .ple_storage = .disk,
        });
        defer eng_disk.deinit();
        if (eng_disk.w.ple_storage != .disk) return error.VerificationFailed;

        const sl0 = &eng_disk.slots[0];
        try eng_disk.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);

        var disk_gen: [3]u32 = undefined;
        disk_gen[0] = try eng_disk.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_disk = try allocator.alloc(f32, eng_disk.w.mc.vocab_size);
        defer allocator.free(logits_disk);
        try eng_disk.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_disk), eng_disk.scratch.logits);

        try sl0.history.append(allocator, disk_gen[0]);
        for (1..3) |step_i| {
            const t = try eng_disk.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len], @intCast(5 + step_i - 1), true, .{});
            disk_gen[step_i] = t;
            try sl0.history.append(allocator, t);
        }
        sl0.history.clearRetainingCapacity();

        var num_d: f64 = 0.0;
        var den_d: f64 = 0.0;
        for (logits_ram, logits_disk) |a, b| {
            const da = @as(f64, a) - @as(f64, b);
            num_d += da * da;
            den_d += @as(f64, a) * @as(f64, a);
        }
        const disk_rel_l2: f64 = if (den_d > 0.0) @sqrt(num_d / den_d) else @sqrt(num_d);
        if (!(disk_rel_l2 <= 1e-6) or !std.mem.eql(u32, &single_gen, &disk_gen)) {
            try out.print("[FAIL] qwen4_e2e_ple_ram_vs_disk: rel_l2={e:.3} ram={any} disk={any}\n", .{ disk_rel_l2, single_gen, disk_gen });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_e2e_ple_ram_vs_disk (rel_l2={e:.3}, 3/3 tok exact)\n", .{disk_rel_l2});
    }
    try out.flush();
}

pub fn runRealQwen4Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
    max_seq_len: u32,
    max_chunk: u32,
    ple_storage: PleStorageMode,
    out: anytype,
) !void {
    var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = max_seq_len,
        .max_chunk = max_chunk,
        .max_active_seqs = 2,
        .ple_storage = ple_storage,
    });
    defer eng.deinit();

    const total_vram_mb = (eng.w.weights_arena.offset + eng.state_arena.offset + eng.scratch_arena.offset) / (1024 * 1024);
    const ple_shards: usize = if (eng.w.num_ple_layers > 0) @intCast(eng.w.mc.split_ngram_parts) else 0;
    const ple_mib: u64 = eng.w.ple_total_bytes / (1024 * 1024);
    try out.print("[REAL] Qwen4-35B-A3B loaded: layers={d} vocab={d} experts={d} ple_shards={d} ple_storage={s} ple_mib={d} total_vram={d} MiB\n", .{
        eng.w.layers.len,
        eng.w.mc.vocab_size,
        eng.w.mc.n_routed_experts,
        ple_shards,
        @tagName(eng.w.ple_storage),
        ple_mib,
        total_vram_mb,
    });
    try out.flush();

    var opt_tok: ?tokenizer_mod.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();

    const fallback_p1 = [_]u32{ 760, 6511, 314, 9338, 369 }; // "The capital of France is"
    var owned_p1: ?[]u32 = null;
    defer if (owned_p1) |p| allocator.free(p);
    var p1_ids: []const u32 = &fallback_p1;

    const p1_text = "The capital of France is";
    const chat_text = "<|im_start|>user\nWhat is 15 * 17? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n";
    if (opt_tok) |*tok| {
        const enc1 = try tok.encode(allocator, p1_text, false);
        owned_p1 = enc1;
        p1_ids = enc1;
        const dec1 = try tok.decode(allocator, enc1, false);
        defer allocator.free(dec1);
        if (!std.mem.eql(u8, dec1, p1_text)) {
            try out.print("[FAIL] real_qwen4_tokenizer_roundtrip (p1): got '{s}'\n", .{dec1});
            return error.VerificationFailed;
        }
        const enc_c = try tok.encode(allocator, chat_text, false);
        defer allocator.free(enc_c);
        const dec_c = try tok.decode(allocator, enc_c, false);
        defer allocator.free(dec_c);
        if (!std.mem.eql(u8, dec_c, chat_text)) {
            try out.print("[FAIL] real_qwen4_tokenizer_roundtrip (chat): got '{s}'\n", .{dec_c});
            return error.VerificationFailed;
        }
        try out.print("[REAL_TOK] prompt=\"{s}\" ids=[", .{p1_text});
        for (enc1, 0..) |tid, i| {
            if (i > 0) try out.print(",", .{});
            try out.print("{d}", .{tid});
        }
        try out.print("]\n", .{});
        try out.flush();
    }

    const vocab: usize = eng.w.mc.vocab_size;
    const gen_n: usize = 16;
    var gen1: [16]u32 = undefined;

    // 1. Single-pass prefill + 16 greedy decode steps on slot 0
    const sl0 = &eng.slots[0];
    try eng.zeroSlotState(sl0);
    sl0.history.clearRetainingCapacity();
    try sl0.history.appendSlice(allocator, p1_ids);

    const t_pf0 = util.common.nowNs();
    gen1[0] = try eng.forwardChunk(sl0, p1_ids, 0, true, .{});
    const t_pf1 = util.common.nowNs();
    const pf_ms: f64 = @as(f64, @floatFromInt(t_pf1 - t_pf0)) / 1.0e6;

    const logits_single = try allocator.alloc(f32, vocab);
    defer allocator.free(logits_single);
    try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_single), eng.scratch.logits);

    try sl0.history.append(allocator, gen1[0]);
    const t_dc0 = util.common.nowNs();
    for (1..gen_n) |step_i| {
        const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
        const t = try eng.forwardChunk(sl0, cur, @intCast(p1_ids.len + step_i - 1), true, .{});
        gen1[step_i] = t;
        try sl0.history.append(allocator, t);
    }
    const t_dc1 = util.common.nowNs();
    const dc_ms: f64 = @as(f64, @floatFromInt(t_dc1 - t_dc0)) / 1.0e6;
    const ms_per_tok: f64 = dc_ms / @as(f64, @floatFromInt(gen_n - 1));
    const tok_s: f64 = 1000.0 / ms_per_tok;

    const dec_gen1: ?[]u8 = if (opt_tok) |*tok| try tok.decode(allocator, &gen1, false) else null;
    defer if (dec_gen1) |d| allocator.free(d);
    try out.print("[PASS] real_qwen4_gen (16 tok, prefill={d:.2} ms, decode={d:.2} ms/tok {d:.2} tok/s): ids=[", .{
        pf_ms, ms_per_tok, tok_s,
    });
    for (gen1, 0..) |tid, i| {
        if (i > 0) try out.print(",", .{});
        try out.print("{d}", .{tid});
    }
    try out.print("] text=\"{s}\"\n", .{dec_gen1 orelse "<no-tokenizer>"});
    try out.flush();

    // 2. Chunked prefill parity ([0..split], [split..]) on slot 1
    const split: usize = @min(@as(usize, 3), p1_ids.len - 1);
    const sl1 = &eng.slots[1];
    try eng.zeroSlotState(sl1);
    sl1.history.clearRetainingCapacity();
    try sl1.history.appendSlice(allocator, p1_ids);
    _ = try eng.forwardChunk(sl1, p1_ids[0..split], 0, false, .{});
    var chunk_gen: [4]u32 = undefined;
    chunk_gen[0] = try eng.forwardChunk(sl1, p1_ids[split..], @intCast(split), true, .{});
    const logits_chunked = try allocator.alloc(f32, vocab);
    defer allocator.free(logits_chunked);
    try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_chunked), eng.scratch.logits);

    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (logits_single, logits_chunked) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] real_qwen4_logits: non-finite logit observed\n", .{});
            return error.VerificationFailed;
        }
        const da = @as(f64, a) - @as(f64, b);
        num += da * da;
        den += @as(f64, a) * @as(f64, a);
    }
    const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    try sl1.history.append(allocator, chunk_gen[0]);
    for (1..chunk_gen.len) |step_i| {
        const cur = sl1.history.items[sl1.history.items.len - 1 .. sl1.history.items.len];
        const t = try eng.forwardChunk(sl1, cur, @intCast(p1_ids.len + step_i - 1), true, .{});
        chunk_gen[step_i] = t;
        try sl1.history.append(allocator, t);
    }
    if (!(rel_l2 <= 5e-3) or !std.math.isFinite(rel_l2) or !(den > 0.0) or !std.mem.eql(u32, gen1[0..4], &chunk_gen)) {
        try out.print(
            "[FAIL] real_qwen4_chunk_parity: rel_l2={e:.3} den={e:.3} single={d},{d},{d},{d} chunk={d},{d},{d},{d}\n",
            .{ rel_l2, den, gen1[0], gen1[1], gen1[2], gen1[3], chunk_gen[0], chunk_gen[1], chunk_gen[2], chunk_gen[3] },
        );
        return error.VerificationFailed;
    }
    try out.print("[PASS] real_qwen4_chunk_parity (chunk{d}+{d} vs single{d} rel_l2={e:.3}, 4/4 tok exact)\n", .{
        split, p1_ids.len - split, p1_ids.len, rel_l2,
    });
    try out.flush();

    // 3. Optional ChatML arithmetic sanity check (if tokenizer is present)
    if (opt_tok) |*tok| {
        const c_ids = try tok.encode(allocator, chat_text, false);
        defer allocator.free(c_ids);
        try eng.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, c_ids);

        var chat_gen = std.ArrayList(u32).empty;
        defer chat_gen.deinit(allocator);
        const first_c = try eng.forwardChunk(sl0, c_ids, 0, true, .{});
        if (!tok.isEos(first_c) and !eng.w.mc.isEosToken(first_c)) {
            try chat_gen.append(allocator, first_c);
            try sl0.history.append(allocator, first_c);
            for (1..24) |step_i| {
                const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
                const t = try eng.forwardChunk(sl0, cur, @intCast(c_ids.len + step_i - 1), true, .{});
                if (tok.isEos(t) or eng.w.mc.isEosToken(t)) break;
                try chat_gen.append(allocator, t);
                try sl0.history.append(allocator, t);
            }
        }
        const chat_out = try tok.decode(allocator, chat_gen.items, true);
        defer allocator.free(chat_out);
        if (std.mem.indexOf(u8, chat_out, "255") == null) {
            try out.print("[FAIL] real_qwen4_chat (in_tok={d}, out_tok={d}): expected '255' in \"{s}\"\n", .{
                c_ids.len, chat_gen.items.len, chat_out,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_qwen4_chat (in_tok={d}, out_tok={d}): \"{s}\"\n", .{
            c_ids.len, chat_gen.items.len, chat_out,
        });
        try out.flush();
    }

    sl0.history.clearRetainingCapacity();
    sl1.history.clearRetainingCapacity();
}
