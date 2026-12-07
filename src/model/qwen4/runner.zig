const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const QsaWsMod = @import("../../mem/qsa_working_set.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const model_config = @import("../../loader/model_config.zig");
const pack_qwen4 = @import("pack.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const backend_mod = @import("../backend.zig");
const mm = @import("../../server/multimodal_decode.zig");
const api = @import("../../server/openai_anthropic.zig");
const io_uring_http = @import("../../server/io_uring_http.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");
const megakernel = @import("megakernel.zig");

comptime {
    if (@sizeOf(abi.Hix2Qwen4QsaPrepArgs) != 112) @compileError("Hix2Qwen4QsaPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxPrepArgs) != 80) @compileError("Hix2Qwen4QsaIdxPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxTopkArgs) != 72) @compileError("Hix2Qwen4QsaIdxTopkArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnArgs) != 104) @compileError("Hix2Qwen4QsaAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnSplitArgs) != 112) @compileError("Hix2Qwen4QsaAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnReduceArgs) != 48) @compileError("Hix2Qwen4QsaAttnReduceArgs size mismatch");
}

pub const PleStorageMode = ngram.PleStorageMode;
pub const parsePleStorageMode = ngram.parsePleStorageMode;

pub const Qwen4EngineConfig = struct {
    max_seq_len: u32 = 8192,
    max_chunk: u32 = 256,
    max_active_seqs: usize = 2,
    served_model_name: []const u8 = "qwen4-35b-a3b",
    ple_storage: PleStorageMode = .auto,
    kv_mode: KvPagerMod.KvCacheMode = .fp16,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_vram_slots_per_layer: usize = 0,
    moe_offload_ram_slots_per_layer: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    moe_lookahead: bool = true,
    enable_megakernel: bool = true,
    kv_blocks_per_layer: usize = 0,
    max_snapshots: usize = 16,
    kv_offload_ram_mb: usize = 0,
    kv_offload_ram_slots: usize = 0,
    kv_offload_disk_path: ?[]const u8 = null,
    qsa_ws_vram_slots: u32 = 0,
    qsa_ws_indexer_budget_override: u32 = 0,
    decode_snapshot_interval: usize = 512,
    enable_graphs: bool = true,

    pub fn moeOffloadEnabled(self: Qwen4EngineConfig) bool {
        return self.moe_offload_vram_mb > 0 or self.moe_offload_vram_slots_per_layer > 0;
    }

    pub fn kvOffloadEnabled(self: Qwen4EngineConfig) bool {
        return self.kv_offload_ram_mb > 0 or self.kv_offload_ram_slots > 0;
    }
};

pub const Qwen4Kernels = struct {
    // HyperConnections
    hc_expand: hal.KernelDesc,
    hc_norm: hal.KernelDesc,
    hc_silu_div: hal.KernelDesc,
    hc_gate_mix: hal.KernelDesc,
    hc_combine: hal.KernelDesc,
    hc_down_silu_inj: hal.KernelDesc,
    hc_up_gate_mix: hal.KernelDesc,
    // PLE
    ple_gate: hal.KernelDesc,
    ple_conv_add: hal.KernelDesc,
    // GDN
    gdn_conv_silu: hal.KernelDesc,
    gdn_step: hal.KernelDesc,
    gdn_recurrence: hal.KernelDesc,
    gdn_norm_gate: hal.KernelDesc,
    // QSA
    qsa_prep: hal.KernelDesc,
    qsa_idx_prep: hal.KernelDesc,
    qsa_idx_ring_commit: hal.KernelDesc,
    qsa_idx_topk: hal.KernelDesc,
    qsa_attn: hal.KernelDesc,
    qsa_attn_split: hal.KernelDesc,
    qsa_attn_reduce: hal.KernelDesc,
    qsa_tail_warmup: hal.KernelDesc,
    qsa_miss_plan: hal.KernelDesc,
    // MoE + Embed
    router_topk8: hal.KernelDesc,
    moe_combine: hal.KernelDesc,
    moe_hc_combine: hal.KernelDesc,
    embed_int8: hal.KernelDesc,
    // Common ops
    dense_gemv: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    softcap_argmax_part: hal.KernelDesc,
    softcap_argmax_final: hal.KernelDesc,
    sample_logits: hal.KernelDesc,
    batch_copy_u32: hal.KernelDesc,
    // HI2 v5.0 & MoE sort
    v5_fwht_quant: hal.KernelDesc,
    v5_unrot_out128: hal.KernelDesc,
    v5_gemv_a8: hal.KernelDesc,
    v5_gemm_a8: hal.KernelDesc,
    v5_gemm_a8_splitk: hal.KernelDesc,
    v5_splitk_reduce: hal.KernelDesc,
    moe_sort_tiles: hal.KernelDesc,
    // Persistent decode megakernel
    decode_megakernel: hal.KernelDesc,
};

pub fn loadQwen4Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Qwen4Kernels {
    const hc_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_hc.hsaco");
    const ple_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_ple.hsaco");
    const gdn_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_gdn.hsaco");
    const qsa_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_qsa.hsaco");
    const qsa_ws_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_qsa_ws.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_moe.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");
    const v5_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v5.hsaco");
    const pa8_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_prefill_a8.hsaco");
    const mega_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_megakernel.hsaco");

    return .{
        .hc_expand = try device.getKernel(hc_mod, "hix2_qwen4_hc_expand_f16"),
        .hc_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_norm_f16"),
        .hc_silu_div = try device.getKernel(hc_mod, "hix2_qwen4_hc_silu_div_f16"),
        .hc_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_gate_mix_f16"),
        .hc_combine = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_f16"),
        .hc_down_silu_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_f16"),
        .hc_up_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_f16"),
        .ple_gate = try device.getKernel(ple_mod, "hix2_qwen4_ple_gate_f16"),
        .ple_conv_add = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_add_f16"),
        .gdn_conv_silu = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_f16"),
        .gdn_step = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_step_f32"),
        .gdn_recurrence = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_f32"),
        .gdn_norm_gate = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_norm_gate_f16"),
        .qsa_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_prep_f16"),
        .qsa_idx_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_f16"),
        .qsa_idx_ring_commit = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_ring_commit_f16"),
        .qsa_idx_topk = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk"),
        .qsa_attn = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_f16"),
        .qsa_attn_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_split_f16"),
        .qsa_attn_reduce = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_reduce_f16"),
        .qsa_tail_warmup = try device.getKernel(qsa_ws_mod, "hix2_qwen4_qsa_tail_union_warmup"),
        .qsa_miss_plan = try device.getKernel(qsa_ws_mod, "hix2_qwen4_qsa_miss_plan"),
        .router_topk8 = try device.getKernel(moe_mod, "hix2_qwen4_router_topk8_f32"),
        .moe_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_f16"),
        .moe_hc_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_f16"),
        .embed_int8 = try device.getKernel(moe_mod, "hix2_qwen4_embed_int8_f16"),
        .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
        .softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32"),
        .softcap_argmax_part = try device.getKernel(common_mod, "hix2_softcap_argmax_part_f32"),
        .softcap_argmax_final = try device.getKernel(common_mod, "hix2_softcap_argmax_final_f32"),
        .sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32"),
        .batch_copy_u32 = try device.getKernel(common_mod, "hix2_batch_copy_u32"),
        .v5_fwht_quant = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8"),
        .v5_unrot_out128 = try device.getKernel(v5_mod, "hix2_v5_unrot_out_128"),
        .v5_gemv_a8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8"),
        .v5_gemm_a8 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8"),
        .v5_gemm_a8_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_splitk"),
        .v5_splitk_reduce = try device.getKernel(v5_mod, "hix2_v5_splitk_reduce"),
        .moe_sort_tiles = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
        .decode_megakernel = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel"),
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

fn computeWeightVramBytes(entries: []const hix2pack.Hix2PackEntry, n_routed_experts: u32, offload_moe: bool) usize {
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
        const is_routed_moe = offload_moe and
            (std.mem.endsWith(u8, ent.name, ".moe.w13.hi2v5blob") or std.mem.endsWith(u8, ent.name, ".moe.w2.hi2v5blob"));
        if (!is_routed_moe) {
            vram_bytes += std.mem.alignForward(usize, @max(@as(usize, @intCast(ent.byte_len)), 64), 128) + 256;
        }
        if (std.mem.endsWith(u8, ent.name, ".hi2v5blob")) {
            const desc_bytes = @as(usize, n_routed_experts) * @sizeOf(abi.Hix2Hi2V5Desc);
            vram_bytes += std.mem.alignForward(usize, @max(desc_bytes, 64), 128) + 256;
        }
    }
    return vram_bytes;
}

fn computePerSlotStateBytes(
    mc: *const model_config.ModelConfig,
    num_ple: usize,
    num_gdn: usize,
    num_qsa: usize,
    max_seq: usize,
    kv_mode: KvPagerMod.KvCacheMode,
) usize {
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
    const qsa_kv_sz = num_blocks * KvPagerMod.bytesPerBlock(kv_mode, h_kv, D, 16);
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

fn computeScratchSizes(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize) [57]usize {
    return computeScratchSizesEx(mc, max_seq, max_m, 1);
}

fn computeScratchSizesEx(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize, max_active_seqs: usize) [57]usize {
    const max_s: usize = @max(max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, max_s * 4), 4);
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
        max_m * vdim * 4, // gdn_y_raw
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
        max_split_toks * h_q * 8 * 2 * 4, // qsa_split_ml
        max_split_toks * h_q * 8 * D * 4, // qsa_split_acc
        max_pairs * 4,
        max_pairs * 4,
        max_pairs * 4,
        max_ctas * @sizeOf(abi.Hix2MoeCtaInfo),
        64,
        max_pairs * x_i8_max_cols,
        max_pairs * 4,
        max_m * H, // aux_x_i8_0
        max_m * H, // aux_x_i8_1
        max_m * 4, // aux_x_sc_0
        max_m * 4, // aux_x_sc_1
        max_m * @max(H, sh_inter), // sh_x_i8
        max_m * 4, // sh_x_sc
        max_pairs * 2 * inter * 2,
        max_pairs * H * 2,
        max_m * 2 * sh_inter * 2,
        max_m * H * 2,
        max_s * H * 2,
        max_s * vocab_size * 4,
        @max(max_s * 4, 64),
        max_s * 64 * 4, // argmax_part_val
        max_s * 64 * 4, // argmax_part_idx
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        @max(top_k, 8) * 4,
        @max(top_k, 8) * 4,
    };
}

fn computeScratchVramBytes(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize) usize {
    return computeScratchVramBytesEx(mc, max_seq, max_m, 1);
}

fn computeScratchVramBytesEx(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize, max_active_seqs: usize) usize {
    const scratch_sizes = computeScratchSizesEx(mc, max_seq, max_m, max_active_seqs);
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
    return estimateServingVramFromPackEx(allocator, pack_path, max_seq, max_chunk, 0, .fp16);
}

pub fn estimateServingVramFromPackEx(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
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
    const offload_moe = (moe_offload_vram_mb > 0);
    const w_bytes = computeWeightVramBytes(stream.entries, mc.n_routed_experts, offload_moe) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    const s_bytes = computePerSlotStateBytes(&mc, num_ple, num_gdn, num_qsa, @intCast(max_seq), kv_mode);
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
    q_copy: ?hal.QueueHandle = null,
    expert_pager: ?expert_pager.MoeExpertPager = null,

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

    fn uploadV5DescsOnly(self: *Qwen4Weights, name: []const u8) !struct { handle: V5WeightHandle, blob_bytes: []align(64) u8 } {
        const blob_bytes = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        errdefer self.allocator.free(blob_bytes);
        if (blob_bytes.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) return error.InvalidBlob;
        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts == 0) {
            return error.InvalidBlobMagic;
        }
        const n_slices: usize = hdr.num_experts;
        const descs_host = try self.allocator.alloc(abi.Hix2Hi2V5Desc, n_slices);
        defer self.allocator.free(descs_host);
        try hi2_v5.fillV5DescsFromBlob(blob_bytes, 0, descs_host);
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
            .handle = .{
                .blob = .{ .va = 0, .offset = 0, .size = 0 },
                .descs = descs_slice,
                .desc0 = d0,
                .num_slices = hdr.num_experts,
                .needs_pair_quant = needs_pair,
            },
            .blob_bytes = blob_bytes,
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
        return initFromPackWithConfig(allocator, device, mem_kind, pack_path, .{
            .ple_storage = ple_storage_req,
        });
    }

    pub fn initFromPackWithConfig(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: Qwen4EngineConfig,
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
        const ple_mode = ngram.resolvePleStorageMode(cfg.ple_storage, ple_total_bytes);

        const offload_moe = cfg.moeOffloadEnabled();
        const vram_bytes = computeWeightVramBytes(stream.entries, mc.n_routed_experts, offload_moe);

        var weights_arena = try arena_mod.VramArena.init(device, 0, vram_bytes, mem_kind);
        errdefer weights_arena.deinit(device);

        const num_layers: usize = @intCast(mc.num_hidden_layers);
        const layers = try allocator.alloc(LayerWeights, num_layers);
        errdefer allocator.free(layers);

        const moe_w13_blobs: ?[][]u8 = if (offload_moe) try allocator.alloc([]u8, num_layers) else null;
        if (moe_w13_blobs) |b| @memset(b, &.{});
        defer if (moe_w13_blobs) |b| {
            for (b) |sl| if (sl.len > 0) allocator.free(@as([]align(64) u8, @alignCast(sl)));
            allocator.free(b);
        };
        const moe_w2_blobs: ?[][]u8 = if (offload_moe) try allocator.alloc([]u8, num_layers) else null;
        if (moe_w2_blobs) |b| @memset(b, &.{});
        defer if (moe_w2_blobs) |b| {
            for (b) |sl| if (sl.len > 0) allocator.free(@as([]align(64) u8, @alignCast(sl)));
            allocator.free(b);
        };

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

            const w13_res = if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l}));
                moe_w13_blobs.?[l] = r.blob_bytes;
                break :blk r.handle;
            } else try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l}));

            const w2_res = if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l}));
                moe_w2_blobs.?[l] = r.blob_bytes;
                break :blk r.handle;
            } else try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l}));

            lw.moe = .{
                .gate = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l})),
                .sh_gate_w = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l})),
                .w13 = w13_res,
                .w2 = w2_res,
                .sh_gate = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v5blob", .{l})),
                .sh_up = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v5blob", .{l})),
                .sh_down = try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v5blob", .{l})),
            };

            self.layers[l] = lw;
            loaded_layers = l + 1;
        }

        if (offload_moe) {
            const qc = try device.createQueue(0, .normal);
            self.q_copy = qc;
            errdefer {
                device.destroyQueue(qc);
                self.q_copy = null;
            }
            var ep = try expert_pager.MoeExpertPager.initFromBlobs(
                allocator,
                device,
                qc,
                moe_w13_blobs.?,
                moe_w2_blobs.?,
                .{
                    .vram_kind = mem_kind,
                    .vram_budget_mb = cfg.moe_offload_vram_mb,
                    .ram_budget_mb = cfg.moe_offload_ram_mb,
                    .vram_slots_per_layer = cfg.moe_offload_vram_slots_per_layer,
                    .ram_slots_per_layer = cfg.moe_offload_ram_slots_per_layer,
                    .disk_path = cfg.moe_offload_disk_path,
                    .min_slots_per_layer = @max(@as(usize, 1), @as(usize, @intCast(mc.num_experts_per_tok))),
                },
            );
            errdefer ep.deinit();
            for (0..num_layers) |l| {
                ep.attachLayerDescTables(
                    l,
                    self.weights_arena.buf,
                    self.layers[l].moe.w13.descs.offset,
                    self.weights_arena.buf,
                    self.layers[l].moe.w2.descs.offset,
                );
            }
            self.expert_pager = ep;
        }

        if (self.ple_storage == .ram or self.num_ple_layers == 0) {
            if (self.stream) |*s| s.deinit();
            self.stream = null;
        }

        return self;
    }

    pub fn deinit(self: *Qwen4Weights) void {
        if (self.expert_pager) |*ep| {
            ep.deinit();
            self.expert_pager = null;
        }
        if (self.q_copy) |qc| {
            self.device.destroyQueue(qc);
            self.q_copy = null;
        }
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

const Qwen4PrefixSnapshot = struct {
    prefix_tokens: usize = 0,
    comp_bytes: usize = 0,
    ple_states: [][]u8 = &.{},
    gdn_cstates: [][]u8 = &.{},
    gdn_rstates: [][]u8 = &.{},
    qsa_rings: [][]u8 = &.{},
    qsa_comps: [][]u8 = &.{},

    fn allocAndCopyArr(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *const arena_mod.VramArena,
        slices: []const arena_mod.VramSlice,
        cap_bytes: ?usize,
    ) ![][]u8 {
        const out = try allocator.alloc([]u8, slices.len);
        var n_init: usize = 0;
        errdefer {
            for (0..n_init) |i| allocator.free(out[i]);
            allocator.free(out);
        }
        for (slices, 0..) |slc, i| {
            const sz = if (cap_bytes) |cb| @min(slc.size, cb) else slc.size;
            const buf = try allocator.alloc(u8, sz);
            errdefer allocator.free(buf);
            if (sz > 0) {
                try arena.copyOut(device, buf, .{ .va = slc.va, .offset = slc.offset, .size = sz });
            }
            out[i] = buf;
            n_init = i + 1;
        }
        return out;
    }

    fn freeArr(allocator: std.mem.Allocator, arr: [][]u8) void {
        for (arr) |b| allocator.free(b);
        if (arr.len > 0) allocator.free(arr);
    }

    fn saveFromSlot(eng: *const Qwen4Engine, sl: *const Qwen4SeqSlot, prefix_tokens: usize) !Qwen4PrefixSnapshot {
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(eng.w.mc.indexer_compress_ratio)));
        const i_d: usize = @intCast(eng.w.mc.indexer_head_dim);
        const comp_bytes = (prefix_tokens / i_comp) * i_d * 2;
        const ple = try allocAndCopyArr(eng.allocator, eng.device, &eng.state_arena, sl.ple_conv_state, null);
        errdefer freeArr(eng.allocator, ple);
        const gdc = try allocAndCopyArr(eng.allocator, eng.device, &eng.state_arena, sl.gdn_conv_state, null);
        errdefer freeArr(eng.allocator, gdc);
        const gdr = try allocAndCopyArr(eng.allocator, eng.device, &eng.state_arena, sl.gdn_rec_state, null);
        errdefer freeArr(eng.allocator, gdr);
        const qr = try allocAndCopyArr(eng.allocator, eng.device, &eng.state_arena, sl.qsa_idx_k_ring, null);
        errdefer freeArr(eng.allocator, qr);
        const qc = try allocAndCopyArr(eng.allocator, eng.device, &eng.state_arena, sl.qsa_idx_k_comp, comp_bytes);
        return .{
            .prefix_tokens = prefix_tokens,
            .comp_bytes = comp_bytes,
            .ple_states = ple,
            .gdn_cstates = gdc,
            .gdn_rstates = gdr,
            .qsa_rings = qr,
            .qsa_comps = qc,
        };
    }

    fn restoreToSlot(self: *const Qwen4PrefixSnapshot, eng: *const Qwen4Engine, sl: *const Qwen4SeqSlot) !void {
        for (self.ple_states, 0..) |b, i| try eng.state_arena.copyIn(eng.device, sl.ple_conv_state[i], b);
        for (self.gdn_cstates, 0..) |b, i| try eng.state_arena.copyIn(eng.device, sl.gdn_conv_state[i], b);
        for (self.gdn_rstates, 0..) |b, i| try eng.state_arena.copyIn(eng.device, sl.gdn_rec_state[i], b);
        for (self.qsa_rings, 0..) |b, i| try eng.state_arena.copyIn(eng.device, sl.qsa_idx_k_ring[i], b);
        for (self.qsa_comps, 0..) |b, i| {
            if (b.len > 0) {
                const dst = sl.qsa_idx_k_comp[i];
                try eng.state_arena.copyIn(eng.device, .{ .va = dst.va, .offset = dst.offset, .size = b.len }, b);
            }
        }
    }

    fn deinit(self: *Qwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
        freeArr(allocator, self.ple_states);
        freeArr(allocator, self.gdn_cstates);
        freeArr(allocator, self.gdn_rstates);
        freeArr(allocator, self.qsa_rings);
        freeArr(allocator, self.qsa_comps);
        self.* = .{};
    }
};

const Qwen4SnapSlot = struct {
    used: bool = false,
    last_used_seq: u64 = 0,
    snap: Qwen4PrefixSnapshot = .{},
};

const Qwen4SwappedState = struct {
    num_blocks: usize = 0,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: u32 = 0,
    cached_prefix_len: usize = 0,
    history: std.ArrayList(u32) = .empty,
    swapped_kv: KvOffloadMod.SwappedSeq = .{},
    snap: Qwen4PrefixSnapshot = .{},
};

const Qwen4WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    swapped: ?Qwen4SwappedState = null,
};

pub const Qwen4SeqSlot = struct {
    slot_idx: usize = 0,
    in_use: bool = false,
    req_id: u64 = 0,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: u32 = 0,
    cached_prefix_len: usize = 0,
    history: std.ArrayList(u32) = .empty,

    ple_conv_state: []arena_mod.VramSlice,
    gdn_conv_state: []arena_mod.VramSlice,
    gdn_rec_state: []arena_mod.VramSlice,
    qsa_idx_k_ring: []arena_mod.VramSlice,
    qsa_idx_k_comp: []arena_mod.VramSlice,
};

pub const Qwen4Scratch = struct {
    tok_ids: arena_mod.VramSlice,
    x: arena_mod.VramSlice,
    s: arena_mod.VramSlice,
    s_hat: arena_mod.VramSlice,
    hc_u: arena_mod.VramSlice,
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
    gdn_y_raw: arena_mod.VramSlice,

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
    qsa_split_ml: arena_mod.VramSlice,
    qsa_split_acc: arena_mod.VramSlice,

    rids: arena_mod.VramSlice,
    rwts: arena_mod.VramSlice,
    srt: arena_mod.VramSlice,
    cta: arena_mod.VramSlice,
    ncta: arena_mod.VramSlice,
    x_i8: arena_mod.VramSlice,
    x_sc: arena_mod.VramSlice,
    aux_x_i8_0: arena_mod.VramSlice,
    aux_x_i8_1: arena_mod.VramSlice,
    aux_x_sc_0: arena_mod.VramSlice,
    aux_x_sc_1: arena_mod.VramSlice,
    sh_x_i8: arena_mod.VramSlice,
    sh_x_sc: arena_mod.VramSlice,
    gu: arena_mod.VramSlice,
    r_out: arena_mod.VramSlice,
    sh_gu: arena_mod.VramSlice,
    sh_out: arena_mod.VramSlice,
    final_h: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    v5_splitk_partial: arena_mod.VramSlice,
    pred_rids: arena_mod.VramSlice,
    pred_rwts: arena_mod.VramSlice,
};

pub const BatchSeqItem = struct {
    sl: *const Qwen4SeqSlot,
    tokens: []const u32,
    pos_start: u32,
    do_sample: bool,
    sampling: api.SamplingParams = .{},
};

const PleSeqSlice = struct {
    history_ptr: [*]const u32,
    history_len: usize,
    pos_start: u32,
    tok_off: u32,
    len: u32,
};

const PleWorker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    w: *const Qwen4Weights,
    disk_reader: ?*ngram.DiskPleReader,
    host_ngram_rids: []u64,
    ple_stage_bufs: [2]hal.GpuBuf,
    ple_ready_sigs: []hal.Signal,
    use_async: bool,

    mutex: std.Io.Mutex = .init,
    cv_work: std.Io.Condition = .init,
    cv_done: std.Io.Condition = .init,
    stop: bool = false,
    has_job: bool = false,
    busy: bool = false,
    job_buf_idx: u8 = 0,
    job_m_tot: u32 = 0,
    job_ple_e_stride: usize = 0,
    job_ng_eos: u32 = 0,
    job_items: []PleSeqSlice,
    job_n_items: usize = 0,
    last_err: ?anyerror = null,
    thread: ?std.Thread = null,

    fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        w: *const Qwen4Weights,
        disk_reader: ?*ngram.DiskPleReader,
        host_ngram_rids: []u64,
        max_active_seqs: usize,
        stage_bytes: usize,
    ) !*PleWorker {
        const pw = try allocator.create(PleWorker);
        errdefer allocator.destroy(pw);

        const max_s = @max(max_active_seqs, 1);
        const job_items = try allocator.alloc(PleSeqSlice, max_s);
        errdefer allocator.free(job_items);

        const num_ple = w.num_ple_layers;
        var stage0: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage1: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var sigs: []hal.Signal = &.{};
        var use_async = false;

        if (num_ple > 0) {
            sigs = try allocator.alloc(hal.Signal, num_ple);
            errdefer allocator.free(sigs);
            var sigs_inited: usize = 0;
            errdefer {
                for (sigs[0..sigs_inited]) |s| device.freeSignal(0, s);
            }
            for (sigs) |*s| {
                s.* = try device.allocSignal(0);
                sigs_inited += 1;
            }
            if (sigs[0].host_ptr != null and sigs[0].handle_va != 0) {
                stage0 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage0);
                stage1 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage1);
                if (stage0.host_ptr != null and stage1.host_ptr != null) {
                    use_async = true;
                } else {
                    device.freeMem(stage1);
                    device.freeMem(stage0);
                    stage0.size = 0;
                    stage1.size = 0;
                }
            }
        }

        pw.* = .{
            .allocator = allocator,
            .io = io,
            .w = w,
            .disk_reader = disk_reader,
            .host_ngram_rids = host_ngram_rids,
            .ple_stage_bufs = .{ stage0, stage1 },
            .ple_ready_sigs = sigs,
            .use_async = use_async,
            .job_items = job_items,
        };
        return pw;
    }

    fn stopAndJoin(self: *PleWorker) void {
        self.mutex.lockUncancelable(self.io);
        self.stop = true;
        self.cv_work.signal(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |thr| {
            thr.join();
            self.thread = null;
        }
    }

    fn freeGpuAndDestroy(self: *PleWorker, device: hal.DeviceHAL, gpu_idle: bool) void {
        self.stopAndJoin();
        if (gpu_idle) {
            if (self.ple_stage_bufs[1].size > 0) device.freeMem(self.ple_stage_bufs[1]);
            if (self.ple_stage_bufs[0].size > 0) device.freeMem(self.ple_stage_bufs[0]);
            for (self.ple_ready_sigs) |s| device.freeSignal(0, s);
        }
        if (self.ple_ready_sigs.len > 0) self.allocator.free(self.ple_ready_sigs);
        self.allocator.free(self.job_items);
        self.allocator.destroy(self);
    }

    fn startJob(
        self: *PleWorker,
        buf_idx: u8,
        m_tot: u32,
        ple_e_stride: usize,
        ng_eos: u32,
        items: []const PleSeqSlice,
    ) !void {
        if (self.thread == null) {
            self.thread = try std.Thread.spawn(.{}, run, .{self});
        }
        std.debug.assert(items.len <= self.job_items.len);
        for (self.ple_ready_sigs) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
        }
        self.mutex.lockUncancelable(self.io);
        std.debug.assert(!self.has_job and !self.busy);
        self.job_buf_idx = buf_idx;
        self.job_m_tot = m_tot;
        self.job_ple_e_stride = ple_e_stride;
        self.job_ng_eos = ng_eos;
        @memcpy(self.job_items[0..items.len], items);
        self.job_n_items = items.len;
        self.last_err = null;
        self.has_job = true;
        self.cv_work.signal(self.io);
        self.mutex.unlock(self.io);
    }

    fn waitDone(self: *PleWorker) !void {
        self.mutex.lockUncancelable(self.io);
        while (self.has_job or self.busy) {
            self.cv_done.waitUncancelable(self.io, &self.mutex);
        }
        const err = self.last_err;
        self.last_err = null;
        self.mutex.unlock(self.io);
        if (err) |e| return e;
    }

    fn gatherForJob(
        self: *PleWorker,
        buf_idx: u8,
        m_tot: u32,
        ple_e_stride: usize,
        ng_eos: u32,
        items: []const PleSeqSlice,
    ) void {
        const mc = &self.w.mc;
        const ple_dim: usize = @intCast(mc.ple_embed_dim);
        const rid_stride: usize = @as(usize, m_tot) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
        const stage_hp = self.ple_stage_bufs[buf_idx].host_ptr.?;
        var released: usize = 0;
        var run_err: ?anyerror = null;

        defer {
            // Never leave GPU blocked on an unreleased host signal if a layer failed.
            if (released < self.ple_ready_sigs.len) {
                for (self.ple_ready_sigs[released..]) |sig| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 0, .release);
                }
            }
            self.mutex.lockUncancelable(self.io);
            if (run_err) |e| self.last_err = e;
            self.busy = false;
            self.cv_done.broadcast(self.io);
            self.mutex.unlock(self.io);
        }

        for (self.w.layers) |*lw| {
            const pw = if (lw.ple) |*p| p else continue;
            const n_ng_heads: usize = pw.ngram_offsets.len;
            const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m_tot) * n_ng_heads];
            const dst_ptr: [*]u16 = @ptrCast(@alignCast(stage_hp + lw.ple_idx * ple_e_stride));
            const e_slice = dst_ptr[0 .. @as(usize, m_tot) * ple_dim];

            for (items) |it| {
                const it_rids = rids_slice[@as(usize, it.tok_off) * n_ng_heads ..][0 .. @as(usize, it.len) * n_ng_heads];
                ngram.computeNgramRowIdsFromHistory(
                    it.history_ptr[0..it.history_len],
                    it.pos_start,
                    it.len,
                    ng_eos,
                    mc.ngram_size,
                    mc.heads_per_ngram,
                    pw.layer_multipliers,
                    pw.ngram_vocab_sizes,
                    pw.ngram_offsets,
                    it_rids,
                ) catch |e| {
                    run_err = e;
                    return;
                };
            }

            switch (pw.ngram_backing) {
                .ram => |rb| ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice) catch |e| {
                    run_err = e;
                    return;
                },
                .disk => |descs| {
                    const job = [_]ngram.DiskPleReader.GatherJob{.{
                        .row_ids = rids_slice,
                        .shards = descs,
                        .spec = pw.ngram_spec,
                        .out_f16 = e_slice,
                    }};
                    self.disk_reader.?.gatherManyToF16(&job) catch |e| {
                        run_err = e;
                        return;
                    };
                },
            }

            asm volatile ("sfence" ::: .{ .memory = true });
            const sig_ptr: *i64 = @ptrCast(@volatileCast(self.ple_ready_sigs[lw.ple_idx].host_ptr.?));
            @atomicStore(i64, sig_ptr, 0, .release);
            released = lw.ple_idx + 1;
        }
    }

    fn run(self: *PleWorker) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (!self.has_job and !self.stop) {
                self.cv_work.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stop and !self.has_job) {
                self.mutex.unlock(self.io);
                return;
            }
            self.has_job = false;
            self.busy = true;
            const buf_idx = self.job_buf_idx;
            const m_tot = self.job_m_tot;
            const ple_e_stride = self.job_ple_e_stride;
            const ng_eos = self.job_ng_eos;
            const n_items = self.job_n_items;
            self.mutex.unlock(self.io);

            self.gatherForJob(buf_idx, m_tot, ple_e_stride, ng_eos, self.job_items[0..n_items]);
        }
    }
};

const StepCandidate = struct {
    slot_idx: usize,
    req_id: u64,
    pos_start: u32,
    len: u32,
    is_decode: bool,
    is_last: bool,
    do_sample: bool,
    sampling: api.SamplingParams,
};

const GRAPH_MAX_BATCH: usize = 16;
const GRAPH_CACHE_CAP: usize = 16;
const GRAPH_KA_CAPACITY: usize = 2 * 1024 * 1024;

const Qwen4GraphKey = struct {
    n_seqs: u16 = 0,
    ple_mode: u8 = 0, // 0=none, 1=async buf0, 2=async buf1, 3=sync
    sampling_mask: u16 = 0,
    sparse_mask: u16 = 0,
    sampling_sig: u64 = 0,
    slots: [GRAPH_MAX_BATCH]u8 = @splat(0xFF),
    split_cnts: [GRAPH_MAX_BATCH]u8 = @splat(0),
};

const Qwen4GraphEntry = struct {
    valid: bool = false,
    key: Qwen4GraphKey = .{},
    last_used: u64 = 0,
    graph: hal.AqlGraph = undefined,
};

const Qwen4GraphCache = struct {
    entries: [GRAPH_CACHE_CAP]Qwen4GraphEntry = @splat(.{}),
    clock: u64 = 0,

    fn find(self: *Qwen4GraphCache, key: Qwen4GraphKey) ?*Qwen4GraphEntry {
        for (&self.entries) |*e| {
            if (e.valid and std.meta.eql(e.key, key)) {
                self.clock += 1;
                e.last_used = self.clock;
                return e;
            }
        }
        return null;
    }

    fn allocSlot(self: *Qwen4GraphCache, allocator: std.mem.Allocator, device: hal.DeviceHAL, key: Qwen4GraphKey) !*Qwen4GraphEntry {
        var victim: ?*Qwen4GraphEntry = null;
        for (&self.entries) |*e| {
            if (!e.valid) {
                victim = e;
                break;
            }
            if (victim == null or e.last_used < victim.?.last_used) {
                victim = e;
            }
        }
        const dst = victim.?;
        if (dst.valid) {
            dst.graph.deinit();
            dst.valid = false;
        }
        dst.graph = try hal.AqlGraph.init(allocator, device, 0, GRAPH_KA_CAPACITY);
        dst.key = key;
        dst.valid = true;
        self.clock += 1;
        dst.last_used = self.clock;
        return dst;
    }

    fn deinit(self: *Qwen4GraphCache) void {
        for (&self.entries) |*e| {
            if (e.valid) {
                e.graph.deinit();
                e.valid = false;
            }
        }
    }
};

const QsaWsRuntime = struct {
    pool: QsaWsMod.QsaWorkingSetPool,
    free_slots: hal.GpuBuf,
    planned_slots: hal.GpuBuf,
    h2d_descs: hal.GpuBuf,
    d2h_descs: hal.GpuBuf,
    miss_count: hal.GpuBuf,
    warm_max_scores: hal.GpuBuf,
    warm_blocks: hal.GpuBuf,
    warm_count: hal.GpuBuf,
    host_reserved_slots: []u32,
    host_sel_blocks: []u32,
    host_planned_slots: []u32,
    host_logical_blocks: []u32,
    host_pinned_slots: []u32,
    host_all_lbs: []u32,
    host_h2d_descs: []abi.Hix2BlitDesc,
    host_d2h_descs: []abi.Hix2BlitDesc,

    fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        num_qsa_layers: usize,
        cfg: Qwen4EngineConfig,
        max_blocks_per_seq: usize,
        max_sel: usize,
        block_bytes: usize,
    ) !QsaWsRuntime {
        var pool = try QsaWsMod.QsaWorkingSetPool.init(allocator, device, .{
            .dev_idx = 0,
            .num_qsa_layers = @intCast(num_qsa_layers),
            .max_seqs = @intCast(@max(cfg.max_active_seqs, 1)),
            .max_blocks_per_seq = @intCast(@max(max_blocks_per_seq, 1)),
            .num_vram_slots = cfg.qsa_ws_vram_slots,
            .block_bytes = block_bytes,
            .vram_kind = mem_kind,
        });
        errdefer pool.deinit();

        const vslots: usize = @intCast(cfg.qsa_ws_vram_slots);
        const sel_cap = @max(max_sel, 1);
        const blks_cap = @max(max_blocks_per_seq, 1);
        const max_descs = @max(vslots, blks_cap);

        const free_slots = try device.allocMem(0, vslots * 4, .host_pinned);
        errdefer device.freeMem(free_slots);
        const planned_slots = try device.allocMem(0, sel_cap * 4, .host_pinned);
        errdefer device.freeMem(planned_slots);
        const h2d_descs = try device.allocMem(0, max_descs * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        errdefer device.freeMem(h2d_descs);
        const d2h_descs = try device.allocMem(0, blks_cap * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        errdefer device.freeMem(d2h_descs);
        const miss_count = try device.allocMem(0, 64, .host_pinned);
        errdefer device.freeMem(miss_count);
        const warm_max_scores = try device.allocMem(0, blks_cap * 4, mem_kind);
        errdefer device.freeMem(warm_max_scores);
        const warm_blocks = try device.allocMem(0, blks_cap * 4, .host_pinned);
        errdefer device.freeMem(warm_blocks);
        const warm_count = try device.allocMem(0, 64, .host_pinned);
        errdefer device.freeMem(warm_count);

        const host_reserved_slots = try allocator.alloc(u32, vslots);
        errdefer allocator.free(host_reserved_slots);
        const host_sel_blocks = try allocator.alloc(u32, sel_cap);
        errdefer allocator.free(host_sel_blocks);
        const host_planned_slots = try allocator.alloc(u32, sel_cap);
        errdefer allocator.free(host_planned_slots);
        const host_logical_blocks = try allocator.alloc(u32, sel_cap);
        errdefer allocator.free(host_logical_blocks);
        const host_pinned_slots = try allocator.alloc(u32, max_descs);
        errdefer allocator.free(host_pinned_slots);
        const host_all_lbs = try allocator.alloc(u32, blks_cap);
        errdefer allocator.free(host_all_lbs);
        const host_h2d_descs = try allocator.alloc(abi.Hix2BlitDesc, max_descs);
        errdefer allocator.free(host_h2d_descs);
        const host_d2h_descs = try allocator.alloc(abi.Hix2BlitDesc, blks_cap);
        errdefer allocator.free(host_d2h_descs);

        return .{
            .pool = pool,
            .free_slots = free_slots,
            .planned_slots = planned_slots,
            .h2d_descs = h2d_descs,
            .d2h_descs = d2h_descs,
            .miss_count = miss_count,
            .warm_max_scores = warm_max_scores,
            .warm_blocks = warm_blocks,
            .warm_count = warm_count,
            .host_reserved_slots = host_reserved_slots,
            .host_sel_blocks = host_sel_blocks,
            .host_planned_slots = host_planned_slots,
            .host_logical_blocks = host_logical_blocks,
            .host_pinned_slots = host_pinned_slots,
            .host_all_lbs = host_all_lbs,
            .host_h2d_descs = host_h2d_descs,
            .host_d2h_descs = host_d2h_descs,
        };
    }

    fn deinit(self: *QsaWsRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        allocator.free(self.host_d2h_descs);
        allocator.free(self.host_h2d_descs);
        allocator.free(self.host_all_lbs);
        allocator.free(self.host_pinned_slots);
        allocator.free(self.host_logical_blocks);
        allocator.free(self.host_planned_slots);
        allocator.free(self.host_sel_blocks);
        allocator.free(self.host_reserved_slots);
        device.freeMem(self.warm_count);
        device.freeMem(self.warm_blocks);
        device.freeMem(self.warm_max_scores);
        device.freeMem(self.miss_count);
        device.freeMem(self.d2h_descs);
        device.freeMem(self.h2d_descs);
        device.freeMem(self.planned_slots);
        device.freeMem(self.free_slots);
        self.pool.deinit();
    }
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
    kv_pager: ?KvPagerMod.KvPager = null,
    qsa_ws: ?QsaWsRuntime = null,
    radix: ?RadixMod.RadixTree = null,
    kv_q_copy: ?hal.QueueHandle = null,
    owns_kv_q_copy: bool = false,
    kv_offload: ?KvOffloadMod.KvOffloadStore = null,
    snaps: []Qwen4SnapSlot,
    snap_lru_clock: u64 = 0,
    scratch: Qwen4Scratch,
    slots: []Qwen4SeqSlot,

    waiting: std.ArrayList(Qwen4WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,

    default_eos_ids: [4]u32 = .{ 0, 0, 0, 0 },
    default_eos_count: u8 = 0,

    zero_descs_buf: hal.GpuBuf,
    zero_descs_per_slot: usize,
    host_ngram_rids: []u64,
    host_ngram_f16: []u16,
    host_rids: []u32,
    host_pred_rids: []u32,
    host_uniq_eids: []u32,
    host_batch_toks: []u32,
    host_batch_out_toks: []u32,
    batch_tok_offs: []u32,
    batch_sample_idx: []u32,
    batch_ple_slices: []PleSeqSlice,
    batch_items: []BatchSeqItem,
    batch_cands: []StepCandidate,
    ple_worker: *PleWorker,
    ple_buf_idx: u8 = 0,
    max_split_toks: u32 = 4,
    disk_ple_jobs: []ngram.DiskPleReader.GatherJob,
    disk_ple_reader: ?ngram.DiskPleReader = null,
    mega_worker: ?megakernel.Qwen4MegaWorker = null,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_kv_offload_demotions: u64 = 0,
    total_kv_offload_promotions: u64 = 0,
    total_seq_swaps_out: u64 = 0,
    total_seq_swaps_in: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    graph_cache: Qwen4GraphCache = .{},
    graph_hits: u64 = 0,
    graph_captures: u64 = 0,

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
        var weights = try Qwen4Weights.initFromPackWithConfig(allocator, device, mem_kind, pack_path, cfg);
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

        // Compute per-slot non-KV state arena size + shared paged QSA KV pool
        const ple_st_sz = HCH * ple_k_m1_dil * 2;
        const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
        const gdn_rec_sz = h_v * d_v * d_k * 4;
        const qsa_ring_sz = i_comp * i_d * 2;
        const qsa_comp_sz = num_comp_blocks * i_d * 2;

        const zero_descs_per_slot: usize = weights.num_ple_layers + 2 * weights.num_gdn_layers + weights.num_qsa_layers;
        const zero_descs_buf = try device.allocMem(
            0,
            @max(@as(usize, 1), cfg.max_active_seqs * zero_descs_per_slot) * @sizeOf(abi.Hix2BatchCopyDesc),
            .host_pinned,
        );
        errdefer device.freeMem(zero_descs_buf);

        const max_ngram_heads: usize = @as(usize, @intCast(mc.ngram_size)) * @as(usize, @intCast(mc.heads_per_ngram));
        const num_ple_slices: usize = @max(@as(usize, 1), weights.num_ple_layers);
        const ple_stage_bytes: usize = num_ple_slices * pleEStrideBytes(max_m, @max(H, @as(usize, @intCast(mc.ple_embed_dim))));
        const host_ngram_rids = try allocator.alloc(u64, num_ple_slices * max_m * @max(@as(usize, 1), max_ngram_heads));
        errdefer allocator.free(host_ngram_rids);
        const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
        const host_ngram_f16 = try allocator.alloc(u16, num_ple_slices * pleEStrideBytes(max_m, ple_emb_dim) / 2);
        errdefer allocator.free(host_ngram_f16);
        const host_rids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_rids);
        const host_pred_rids = try allocator.alloc(u32, @max(top_k, 1));
        errdefer allocator.free(host_pred_rids);
        const host_uniq_eids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_uniq_eids);
        const max_s: usize = @max(cfg.max_active_seqs, 1);
        const max_split_toks: usize = @max(@min(max_m, max_s * 4), 4);
        const host_batch_toks = try allocator.alloc(u32, @max(max_m, 1));
        errdefer allocator.free(host_batch_toks);
        const host_batch_out_toks = try allocator.alloc(u32, max_s);
        errdefer allocator.free(host_batch_out_toks);
        const batch_tok_offs = try allocator.alloc(u32, max_s);
        errdefer allocator.free(batch_tok_offs);
        const batch_sample_idx = try allocator.alloc(u32, max_s);
        errdefer allocator.free(batch_sample_idx);
        const batch_ple_slices = try allocator.alloc(PleSeqSlice, max_s);
        errdefer allocator.free(batch_ple_slices);
        const batch_items = try allocator.alloc(BatchSeqItem, max_s);
        errdefer allocator.free(batch_items);
        const batch_cands = try allocator.alloc(StepCandidate, max_s);
        errdefer allocator.free(batch_cands);
        const disk_ple_jobs = try allocator.alloc(ngram.DiskPleReader.GatherJob, num_ple_slices);
        errdefer allocator.free(disk_ple_jobs);
        const ple_worker = try PleWorker.init(
            allocator,
            io,
            device,
            &weights,
            null,
            host_ngram_rids,
            cfg.max_active_seqs,
            ple_stage_bytes,
        );
        errdefer ple_worker.freeGpuAndDestroy(device, true);

        const non_kv_per_slot =
            weights.num_ple_layers * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
            weights.num_gdn_layers * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
            weights.num_qsa_layers * (std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + 512);
        const use_qsa_ws = (weights.num_qsa_layers > 0 and cfg.qsa_ws_vram_slots > 0);
        const kv_blocks: usize = if (cfg.kv_blocks_per_layer > 0) cfg.kv_blocks_per_layer else cfg.max_active_seqs * num_blocks;
        const qsa_specs = try allocator.alloc(KvPagerMod.KvLayerSpec, weights.num_qsa_layers);
        defer allocator.free(qsa_specs);
        @memset(qsa_specs, KvPagerMod.KvLayerSpec{ .window = 0 });
        const kv_arena_bytes = if (weights.num_qsa_layers > 0 and !use_qsa_ws)
            KvPagerMod.KvPager.requiredArenaBytes(cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D)
        else
            0;
        const state_bytes = cfg.max_active_seqs * non_kv_per_slot + kv_arena_bytes + 16384;

        var state_arena = try arena_mod.VramArena.init(device, 0, state_bytes, mem_kind);
        errdefer state_arena.deinit(device);

        const slots = try allocator.alloc(Qwen4SeqSlot, cfg.max_active_seqs);
        errdefer allocator.free(slots);
        var slots_inited: usize = 0;
        errdefer {
            for (slots[0..slots_inited]) |*sl| {
                allocator.free(sl.ple_conv_state);
                allocator.free(sl.gdn_conv_state);
                allocator.free(sl.gdn_rec_state);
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

            const qr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
            errdefer allocator.free(qr_arr);
            for (qr_arr) |*v| v.* = try state_arena.alloc(qsa_ring_sz, 256);

            const qc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
            errdefer allocator.free(qc_arr);
            for (qc_arr) |*v| v.* = try state_arena.alloc(qsa_comp_sz, 256);

            slots[si] = .{
                .slot_idx = si,
                .ple_conv_state = p_arr,
                .gdn_conv_state = gc_arr,
                .gdn_rec_state = gr_arr,
                .qsa_idx_k_ring = qr_arr,
                .qsa_idx_k_comp = qc_arr,
            };
            slots_inited = si + 1;
        }

        var kv_pager_opt: ?KvPagerMod.KvPager = if (weights.num_qsa_layers > 0 and !use_qsa_ws)
            try KvPagerMod.KvPager.init(allocator, device, &state_arena, cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D)
        else
            null;
        errdefer if (kv_pager_opt) |*kp| kp.deinit();

        var qsa_ws_opt: ?QsaWsRuntime = if (use_qsa_ws)
            try QsaWsRuntime.init(
                allocator,
                device,
                mem_kind,
                weights.num_qsa_layers,
                cfg,
                num_blocks,
                max_sel,
                KvPagerMod.bytesPerBlock(cfg.kv_mode, h_kv, D, blk_sz),
            )
        else
            null;
        errdefer if (qsa_ws_opt) |*ws| ws.deinit(allocator, device);

        var radix_opt: ?RadixMod.RadixTree = if (weights.num_qsa_layers > 0 and !use_qsa_ws) blk: {
            const l_idxs = try allocator.alloc(usize, weights.num_qsa_layers);
            defer allocator.free(l_idxs);
            for (0..weights.num_qsa_layers) |qi| l_idxs[qi] = qi;
            break :blk RadixMod.RadixTree.initWithLayers(allocator, l_idxs);
        } else null;
        errdefer if (radix_opt) |*rt| rt.deinit();

        var kv_q_copy: ?hal.QueueHandle = weights.q_copy;
        var owns_kv_q_copy = false;
        errdefer if (owns_kv_q_copy) {
            if (kv_q_copy) |kc| device.destroyQueue(kc);
        };
        var kv_offload_opt: ?KvOffloadMod.KvOffloadStore = null;
        if (cfg.kvOffloadEnabled()) {
            if (kv_pager_opt) |*kp| {
                if (kv_q_copy == null) {
                    kv_q_copy = try device.createQueue(0, .normal);
                    owns_kv_q_copy = true;
                }
                const slot_bytes = std.mem.alignForward(usize, weights.num_qsa_layers * kp.block_bytes, 4096);
                const n_ram = if (cfg.kv_offload_ram_slots > 0)
                    cfg.kv_offload_ram_slots
                else
                    @max(@as(usize, 4), (cfg.kv_offload_ram_mb * 1024 * 1024) / @max(@as(usize, 1), slot_bytes));
                kv_offload_opt = try KvOffloadMod.KvOffloadStore.init(allocator, device, kv_q_copy, .{
                    .dev_idx = 0,
                    .block_bytes = kp.block_bytes,
                    .num_tracked_layers = weights.num_qsa_layers,
                    .num_ram_slots = n_ram,
                    .disk_path = cfg.kv_offload_disk_path,
                });
            }
        }
        errdefer if (kv_offload_opt) |*kvo| kvo.deinit();

        const snap_n = @max(@as(usize, 1), cfg.max_snapshots);
        const snaps = try allocator.alloc(Qwen4SnapSlot, snap_n);
        errdefer allocator.free(snaps);
        @memset(snaps, Qwen4SnapSlot{});

        const qsa_score_stride = max_seq / i_comp + 1;
        const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
        const scratch_bytes = computeScratchVramBytesEx(mc, max_seq, max_m, cfg.max_active_seqs);

        var scratch_arena = try arena_mod.VramArena.init(device, 0, scratch_bytes, mem_kind);
        errdefer scratch_arena.deinit(device);

        const scratch = Qwen4Scratch{
            .tok_ids = try scratch_arena.alloc(max_m * 4, 256),
            .x = try scratch_arena.alloc(max_m * H * 2, 256),
            .s = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .s_hat = try scratch_arena.alloc(max_m * HCH * 2, 256),
            .hc_u = try scratch_arena.alloc(max_m * R_hc * 2, 256),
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
            .gdn_y_raw = try scratch_arena.alloc(max_m * vdim * 4, 256),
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
            .qsa_split_ml = try scratch_arena.alloc(max_split_toks * h_q * 8 * 2 * 4, 256),
            .qsa_split_acc = try scratch_arena.alloc(max_split_toks * h_q * 8 * D * 4, 256),
            .rids = try scratch_arena.alloc(max_pairs * 4, 256),
            .rwts = try scratch_arena.alloc(max_pairs * 4, 256),
            .srt = try scratch_arena.alloc(max_pairs * 4, 256),
            .cta = try scratch_arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 256),
            .ncta = try scratch_arena.alloc(64, 256),
            .x_i8 = try scratch_arena.alloc(max_pairs * x_i8_max_cols, 256),
            .x_sc = try scratch_arena.alloc(max_pairs * 4, 256),
            .aux_x_i8_0 = try scratch_arena.alloc(max_m * H, 256),
            .aux_x_i8_1 = try scratch_arena.alloc(max_m * H, 256),
            .aux_x_sc_0 = try scratch_arena.alloc(max_m * 4, 256),
            .aux_x_sc_1 = try scratch_arena.alloc(max_m * 4, 256),
            .sh_x_i8 = try scratch_arena.alloc(max_m * @max(H, sh_inter), 256),
            .sh_x_sc = try scratch_arena.alloc(max_m * 4, 256),
            .gu = try scratch_arena.alloc(max_pairs * 2 * inter * 2, 256),
            .r_out = try scratch_arena.alloc(max_pairs * H * 2, 256),
            .sh_gu = try scratch_arena.alloc(max_m * 2 * sh_inter * 2, 256),
            .sh_out = try scratch_arena.alloc(max_m * H * 2, 256),
            .final_h = try scratch_arena.alloc(max_s * H * 2, 256),
            .logits = try scratch_arena.alloc(max_s * vocab_size * 4, 256),
            .out_tok = try scratch_arena.alloc(@max(max_s * 4, 64), 256),
            .argmax_part_val = try scratch_arena.alloc(max_s * 64 * 4, 256),
            .argmax_part_idx = try scratch_arena.alloc(max_s * 64 * 4, 256),
            .v5_splitk_partial = try scratch_arena.alloc(hi2_v5.V5_SPLITK_MAX_ELEMS * 4, 256),
            .pred_rids = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
            .pred_rwts = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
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
            .kv_pager = kv_pager_opt,
            .qsa_ws = qsa_ws_opt,
            .radix = radix_opt,
            .kv_q_copy = kv_q_copy,
            .owns_kv_q_copy = owns_kv_q_copy,
            .kv_offload = kv_offload_opt,
            .snaps = snaps,
            .scratch = scratch,
            .slots = slots,
            .zero_descs_buf = zero_descs_buf,
            .zero_descs_per_slot = zero_descs_per_slot,
            .host_ngram_rids = host_ngram_rids,
            .host_ngram_f16 = host_ngram_f16,
            .host_rids = host_rids,
            .host_pred_rids = host_pred_rids,
            .host_uniq_eids = host_uniq_eids,
            .host_batch_toks = host_batch_toks,
            .host_batch_out_toks = host_batch_out_toks,
            .batch_tok_offs = batch_tok_offs,
            .batch_sample_idx = batch_sample_idx,
            .batch_ple_slices = batch_ple_slices,
            .batch_items = batch_items,
            .batch_cands = batch_cands,
            .ple_worker = ple_worker,
            .max_split_toks = @intCast(max_split_toks),
            .disk_ple_jobs = disk_ple_jobs,
            .disk_ple_reader = disk_ple_reader,
        };
        eng.ple_worker.w = &eng.w;
        eng.ple_worker.disk_reader = if (eng.disk_ple_reader) |*dr| dr else null;
        eng.setEosTokens(mc.eosTokenSlice());
        if (cfg.enable_megakernel and
            eng.w.expert_pager == null and
            cfg.kv_mode == .fp16 and
            eng.qsa_ws == null and
            cfg.qsa_ws_indexer_budget_override == 0)
        {
            errdefer if (eng.mega_worker) |*mw| mw.deinit(true);
            try eng.initMegaWorker();
        }
        return eng;
    }

    fn initMegaWorker(self: *Qwen4Engine) !void {
        const mc = &self.w.mc;
        const num_layers = self.w.layers.len;
        const max_s = self.slots.len;

        const layers_in = try self.allocator.alloc(megakernel.LayerBuildInput, num_layers);
        defer self.allocator.free(layers_in);
        for (self.w.layers, 0..) |*lw, l| {
            const ple_in: ?megakernel.PleLayerInput = if (lw.ple) |*pw| .{
                .ple_idx = @intCast(lw.ple_idx),
                .key_proj_va = pw.key_proj.va,
                .value_proj_va = pw.value_proj.va,
                .norm_key_va = pw.norm_key.va,
                .norm_query_va = pw.norm_query.va,
                .norm_conv_va = pw.norm_conv.va,
                .conv1d_va = pw.conv1d.va,
            } else null;
            const attn_in: megakernel.AttnInput = switch (lw.attn) {
                .gdn => |*gw| .{ .gdn = .{
                    .qkv_descs_va = gw.qkv.descs.va,
                    .z_descs_va = gw.z.descs.va,
                    .out_descs_va = gw.out.descs.va,
                    .in_proj_a_va = gw.in_proj_a.va,
                    .in_proj_b_va = gw.in_proj_b.va,
                    .conv1d_va = gw.conv1d.va,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .norm_va = gw.norm.va,
                } },
                .qsa => |*qw| .{ .qsa = .{
                    .q_descs_va = qw.q.descs.va,
                    .k_descs_va = qw.k.descs.va,
                    .v_descs_va = qw.v.descs.va,
                    .o_descs_va = qw.o.descs.va,
                    .q_norm_va = qw.q_norm.va,
                    .k_norm_va = qw.k_norm.va,
                    .idx_qk_va = qw.idx_qk.va,
                    .idx_q_ln_va = qw.idx_q_ln.va,
                    .idx_k_ln_va = qw.idx_k_ln.va,
                    .kv_pool_va = if (self.kv_pager) |*kp| kp.kv_pool_slices[lw.sub_idx].va else 0,
                } },
            };
            layers_in[l] = .{
                .ple = ple_in,
                .sub_idx = @intCast(lw.sub_idx),
                .attn_hc = .{
                    .norm_va = lw.attn_hc.norm.va,
                    .down_va = lw.attn_hc.down.va,
                    .up_va = lw.attn_hc.up.va,
                    .inj_va = lw.attn_hc.inj.va,
                },
                .mlp_hc = .{
                    .norm_va = lw.mlp_hc.norm.va,
                    .down_va = lw.mlp_hc.down.va,
                    .up_va = lw.mlp_hc.up.va,
                    .inj_va = lw.mlp_hc.inj.va,
                },
                .attn = attn_in,
                .moe = .{
                    .gate_va = lw.moe.gate.va,
                    .w13_descs_va = lw.moe.w13.descs.va,
                    .w2_descs_va = lw.moe.w2.descs.va,
                    .w13_needs_pair_quant = lw.moe.w13.needs_pair_quant,
                    .sh_gate_w_va = lw.moe.sh_gate_w.va,
                    .sh_gate_descs_va = lw.moe.sh_gate.descs.va,
                    .sh_up_descs_va = lw.moe.sh_up.descs.va,
                    .sh_down_descs_va = lw.moe.sh_down.descs.va,
                },
            };
        }

        const sls_in = try self.allocator.alloc(megakernel.SlotLayerStateInput, max_s * num_layers);
        defer self.allocator.free(sls_in);
        for (self.slots, 0..) |*sl, si| {
            for (self.w.layers, 0..) |*lw, l| {
                const is_qsa = (lw.attn == .qsa);
                const bt_va: u64 = if (is_qsa) blk: {
                    if (self.kv_pager) |*kp| {
                        const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                        break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                    }
                    break :blk 0;
                } else 0;
                sls_in[si * num_layers + l] = .{
                    .ple_conv_state_va = if (lw.ple != null) sl.ple_conv_state[lw.ple_idx].va else 0,
                    .gdn_conv_state_va = if (!is_qsa) sl.gdn_conv_state[lw.sub_idx].va else 0,
                    .gdn_rec_state_va = if (!is_qsa) sl.gdn_rec_state[lw.sub_idx].va else 0,
                    .qsa_block_table_va = bt_va,
                    .qsa_idx_k_ring_va = if (is_qsa) sl.qsa_idx_k_ring[lw.sub_idx].va else 0,
                    .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                };
            }
        }

        const ple_sig_vas = try self.allocator.alloc(u64, self.ple_worker.ple_ready_sigs.len);
        defer self.allocator.free(ple_sig_vas);
        for (self.ple_worker.ple_ready_sigs, 0..) |s, i| {
            ple_sig_vas[i] = s.valueVa();
        }

        const ple_e_stride: u64 = @intCast(pleEStrideBytes(1, mc.ple_embed_dim));
        self.mega_worker = try megakernel.Qwen4MegaWorker.init(
            self.allocator,
            self.device,
            self.q,
            self.weightsMemKind(),
            self.k.decode_megakernel,
            .{
                .mc = mc,
                .max_seq_len = self.cfg.max_seq_len,
                .max_active_seqs = @intCast(max_s),
                .num_ple_layers = @intCast(self.w.num_ple_layers),
                .ple_e_stride_bytes = ple_e_stride,
                .use_async_ple = self.ple_worker.use_async,
                .ple_stage_buf_vas = .{ self.ple_worker.ple_stage_bufs[0].va, self.ple_worker.ple_stage_bufs[1].va },
                .ple_ready_sig_vas = ple_sig_vas,
                .embed_row_i8_va = self.w.embed_row_i8.va,
                .embed_row_scale_va = self.w.embed_row_scale.va,
                .final_hc_norm_va = self.w.final_hc_norm.va,
                .final_hc_down_va = self.w.final_hc_down.va,
                .final_hc_up_va = self.w.final_hc_up.va,
                .lm_head_descs_va = self.w.lm_head.descs.va,
                .layers = layers_in,
                .slot_layer_states = sls_in,
                .scratch = .{
                    .x_va = self.scratch.x.va,
                    .s_va = self.scratch.s.va,
                    .s_hat_va = self.scratch.s_hat.va,
                    .hc_u_va = self.scratch.hc_u.va,
                    .hc_inj_va = self.scratch.hc_inj.va,
                    .blk_in_va = self.scratch.blk_in.va,
                    .sub_out_va = self.scratch.sub_out.va,
                    .ple_e_va = self.scratch.ple_e.va,
                    .ple_key_va = self.scratch.ple_key.va,
                    .ple_val_va = self.scratch.ple_val.va,
                    .ple_gated_va = self.scratch.ple_gated.va,
                    .ple_conv_in_va = self.scratch.ple_conv_in.va,
                    .gdn_qkv_va = self.scratch.gdn_qkv.va,
                    .gdn_z_va = self.scratch.gdn_z.va,
                    .gdn_a_va = self.scratch.gdn_a.va,
                    .gdn_b_va = self.scratch.gdn_b.va,
                    .gdn_y_raw_va = self.scratch.gdn_y_raw.va,
                    .gdn_out_va = self.scratch.gdn_out.va,
                    .qsa_q_gate_va = self.scratch.qsa_q_gate.va,
                    .qsa_k_va = self.scratch.qsa_k.va,
                    .qsa_v_va = self.scratch.qsa_v.va,
                    .qsa_q_va = self.scratch.qsa_q.va,
                    .qsa_gate_va = self.scratch.qsa_gate.va,
                    .qsa_idx_qk_va = self.scratch.qsa_idx_qk.va,
                    .qsa_idx_q_va = self.scratch.qsa_idx_q.va,
                    .qsa_scores_va = self.scratch.qsa_scores.va,
                    .qsa_sel_blocks_va = self.scratch.qsa_sel_blocks.va,
                    .qsa_sel_counts_va = self.scratch.qsa_sel_counts.va,
                    .qsa_split_ml_va = self.scratch.qsa_split_ml.va,
                    .qsa_split_acc_va = self.scratch.qsa_split_acc.va,
                    .qsa_attn_out_va = self.scratch.qsa_attn_out.va,
                    .router_ids_va = self.scratch.rids.va,
                    .router_wts_va = self.scratch.rwts.va,
                    .x_i8_va = self.scratch.x_i8.va,
                    .x_sc_va = self.scratch.x_sc.va,
                    .aux_x_i8_0_va = self.scratch.aux_x_i8_0.va,
                    .aux_x_i8_1_va = self.scratch.aux_x_i8_1.va,
                    .aux_x_sc_0_va = self.scratch.aux_x_sc_0.va,
                    .aux_x_sc_1_va = self.scratch.aux_x_sc_1.va,
                    .sh_x_i8_va = self.scratch.sh_x_i8.va,
                    .sh_x_sc_va = self.scratch.sh_x_sc.va,
                    .gu_va = self.scratch.gu.va,
                    .r_out_va = self.scratch.r_out.va,
                    .sh_gu_va = self.scratch.sh_gu.va,
                    .sh_out_va = self.scratch.sh_out.va,
                    .final_h_va = self.scratch.final_h.va,
                    .logits_va = self.scratch.logits.va,
                },
            },
        );
    }

    fn weightsMemKind(self: *const Qwen4Engine) hal.MemKind {
        return if (self.state_arena.buf.kind == .host_vram_bar) .host_vram_bar else .device_cached;
    }

    pub fn stopMegaWorker(self: *Qwen4Engine) void {
        if (self.mega_worker) |*mw| {
            mw.stopWorker();
        }
    }

    fn freeSwappedState(self: *Qwen4Engine, sw: *Qwen4SwappedState) void {
        if (self.kv_offload) |*kvo| {
            kvo.freeSwappedSeq(self.allocator, &sw.swapped_kv);
        }
        sw.snap.deinit(self.allocator);
        sw.history.deinit(self.allocator);
        sw.* = .{};
    }

    pub fn clearRadixCache(self: *Qwen4Engine) void {
        if (self.kv_offload) |*kvo| kvo.drainAll() catch {};
        if (self.radix) |*rt| {
            if (self.kv_pager) |*kp| {
                const st: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| kvo else null;
                _ = rt.clearAllWithOffload(kp, st);
            }
        }
        for (self.snaps) |*ss| {
            if (ss.used) {
                ss.snap.deinit(self.allocator);
                ss.used = false;
                ss.last_used_seq = 0;
            }
        }
    }

    pub fn deinit(self: *Qwen4Engine) void {
        self.stopMegaWorker();
        self.ple_worker.stopAndJoin();
        var gpu_idle = true;
        self.device.submitBarrier(self.q, &.{}, &self.drain_sig) catch {
            gpu_idle = false;
        };
        if (gpu_idle) {
            self.device.waitSignal(self.q, &self.drain_sig, 5_000_000_000) catch {
                gpu_idle = false;
            };
        }
        if (self.mega_worker) |*mw| {
            mw.deinit(gpu_idle);
            self.mega_worker = null;
        }
        if (self.kv_offload) |*kvo| kvo.drainAll() catch {};

        self.clearRadixCache();
        if (self.radix) |*rt| rt.deinit();
        self.allocator.free(self.snaps);

        for (self.waiting.items) |*wr| {
            if (wr.swapped) |*sw| self.freeSwappedState(sw);
            self.allocator.free(wr.prompt_tokens);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (self.slots) |*sl| {
            sl.history.deinit(self.allocator);
            self.allocator.free(sl.ple_conv_state);
            self.allocator.free(sl.gdn_conv_state);
            self.allocator.free(sl.gdn_rec_state);
            self.allocator.free(sl.qsa_idx_k_ring);
            self.allocator.free(sl.qsa_idx_k_comp);
        }
        self.allocator.free(self.slots);
        self.ple_worker.freeGpuAndDestroy(self.device, gpu_idle);
        self.allocator.free(self.host_ngram_rids);
        self.allocator.free(self.host_ngram_f16);
        self.allocator.free(self.host_rids);
        self.allocator.free(self.host_pred_rids);
        self.allocator.free(self.host_uniq_eids);
        self.allocator.free(self.host_batch_toks);
        self.allocator.free(self.host_batch_out_toks);
        self.allocator.free(self.batch_tok_offs);
        self.allocator.free(self.batch_sample_idx);
        self.allocator.free(self.batch_ple_slices);
        self.allocator.free(self.batch_items);
        self.allocator.free(self.batch_cands);
        self.allocator.free(self.disk_ple_jobs);
        if (self.disk_ple_reader) |*dr| dr.deinit();
        if (self.kv_offload) |*kvo| {
            kvo.deinit();
            self.kv_offload = null;
        }
        if (self.owns_kv_q_copy) {
            if (self.kv_q_copy) |kc| self.device.destroyQueue(kc);
        }
        if (self.kv_pager) |*kp| kp.deinit();
        if (self.qsa_ws) |*ws| {
            ws.deinit(self.allocator, self.device);
            self.qsa_ws = null;
        }
        if (gpu_idle) {
            self.graph_cache.deinit();
            self.device.freeMem(self.zero_descs_buf);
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

    pub fn zeroSlotState(self: *Qwen4Engine, sl: *const Qwen4SeqSlot) !void {
        self.stopMegaWorker();
        if (self.kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
        if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(sl.slot_idx));
        const base_idx = sl.slot_idx * self.zero_descs_per_slot;
        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(self.zero_descs_buf.host_ptr.?));
        var n_descs: usize = 0;
        const groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (groups) |arr| {
            for (arr) |s| {
                descs[base_idx + n_descs] = .{
                    .src_va = 0,
                    .dst_va = s.va,
                    .count_u32 = @intCast(s.size / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
        }
        if (n_descs == 0) return;
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.zero_descs_buf.va + base_idx * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .acquire = .system });
    }

    const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
    const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
    const q_sys = hal.DispatchOpts{ .barrier = true, .acquire = .system, .release = .system, .flush_doorbell = false };

    fn effectiveIndexerBudget(self: *const Qwen4Engine) u32 {
        if (self.cfg.qsa_ws_indexer_budget_override > 0) {
            return @min(self.cfg.qsa_ws_indexer_budget_override, self.w.mc.indexer_budget);
        }
        return self.w.mc.indexer_budget;
    }

    fn writeHostBuf(device: hal.DeviceHAL, buf: hal.GpuBuf, bytes: []const u8) !void {
        if (bytes.len == 0) return;
        if (buf.host_ptr) |hp| {
            @memcpy(hp[0..bytes.len], bytes);
        } else {
            try device.copyH2D(buf, 0, bytes);
        }
    }

    fn readHostBuf(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf) !void {
        if (dst.len == 0) return;
        if (buf.host_ptr) |hp| {
            @memcpy(dst, hp[0..dst.len]);
        } else {
            try device.copyD2H(dst, buf, 0);
        }
    }

    fn syncComputeQueue(self: *Qwen4Engine) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
    }

    fn runQsaLayerWorkingSet(
        self: *Qwen4Engine,
        ws: *QsaWsRuntime,
        lw: LayerWeights,
        qw: LayerQsaWeights,
        items: []const BatchSeqItem,
    ) !void {
        const mc = &self.w.mc;
        const max_seq: u32 = self.cfg.max_seq_len;
        const h_q: u32 = mc.num_attention_heads;
        const h_kv: u32 = mc.num_key_value_heads;
        const D: u32 = mc.head_dim;
        const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
        const i_h: u32 = mc.indexer_n_heads;
        const i_d: u32 = mc.indexer_head_dim;
        const i_comp: u32 = mc.indexer_compress_ratio;
        const eff_budget: u32 = self.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        const cpl: u32 = @max(@as(u32, 1), 16 / i_comp);
        const qsa_score_stride: u64 = @as(u64, max_seq) / @as(u64, @max(@as(u32, 1), i_comp)) + 1;
        const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
        const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));
        const layer_idx: u16 = @intCast(lw.sub_idx);
        const kv_pool_va = ws.pool.vramPoolVa();
        const max_blks_per_wave: u32 = ws.pool.cfg.num_vram_slots;

        try self.syncComputeQueue();

        for (items, 0..) |it, bi| {
            const toff: u64 = self.batch_tok_offs[bi];
            const len_i: u32 = @intCast(it.tokens.len);
            const seq_len_total_i: u32 = it.pos_start + len_i;
            const seq_idx: u16 = @intCast(it.sl.slot_idx);
            const ram_base = try ws.pool.ramBaseSlot(seq_idx, layer_idx);
            const ws_bt_va = ws.pool.residencyVa() + @as(u64, ram_base) * 4;

            // Phase A: Write K/V into global VRAM working-set pool (chunked by num_vram_slots)
            // and immediately mirror modified blocks to host_pinned RAM.
            var sub_off: u32 = 0;
            while (sub_off < len_i) {
                const sub_pos: u32 = it.pos_start + sub_off;
                const lb0: u32 = sub_pos / 16;
                const lb_cap: u32 = lb0 + max_blks_per_wave - 1;
                const max_pos_end: u32 = (lb_cap + 1) * 16;
                const sub_end: u32 = @min(seq_len_total_i, max_pos_end);
                const sub_len: u32 = sub_end - sub_pos;
                const lb1: u32 = (sub_end - 1) / 16;

                var n_pre_h2d: u32 = 0;
                var n_touched: u32 = 0;
                var lb: u32 = lb0;
                while (lb <= lb1) : (lb += 1) {
                    const pin = try ws.pool.pinAndTouch(.{
                        .seq_idx = seq_idx,
                        .layer_idx = layer_idx,
                        .logical_blk = lb,
                    });
                    ws.host_pinned_slots[n_touched] = pin.vram_slot;
                    if (!pin.hit and lb * 16 < sub_pos) {
                        ws.host_h2d_descs[n_pre_h2d] = .{
                            .dst_va = ws.pool.vramSlotVa(pin.vram_slot),
                            .src_va = ws.pool.ramSlotVa(pin.ram_slot),
                            .nbytes = ws.pool.cfg.block_bytes,
                            .flags = 0,
                        };
                        n_pre_h2d += 1;
                    }
                    ws.host_d2h_descs[n_touched] = .{
                        .dst_va = ws.pool.ramSlotVa(pin.ram_slot),
                        .src_va = ws.pool.vramSlotVa(pin.vram_slot),
                        .nbytes = ws.pool.cfg.block_bytes,
                        .flags = 0,
                    };
                    n_touched += 1;
                }

                if (n_pre_h2d > 0) {
                    try writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..n_pre_h2d]));
                    try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, n_pre_h2d, null);
                }

                const qpa = abi.Hix2Qwen4QsaPrepArgs{
                    .q_gate_va = self.scratch.qsa_q_gate.va + (toff + sub_off) * @as(u64, h_q * 2 * D) * 2,
                    .k_va = self.scratch.qsa_k.va + (toff + sub_off) * @as(u64, h_kv * D) * 2,
                    .v_va = self.scratch.qsa_v.va + (toff + sub_off) * @as(u64, h_kv * D) * 2,
                    .q_norm_w_va = qw.q_norm.va,
                    .k_norm_w_va = qw.k_norm.va,
                    .q_out_va = self.scratch.qsa_q.va + (toff + sub_off) * @as(u64, h_q * D) * 2,
                    .gate_out_va = self.scratch.qsa_gate.va + (toff + sub_off) * @as(u64, h_q * D) * 2,
                    .kv_pool_va = kv_pool_va,
                    .block_table_va = ws_bt_va,
                    .m_tokens = sub_len,
                    .pos_start = sub_pos,
                    .num_q_heads = h_q,
                    .num_kv_heads = h_kv,
                    .head_dim = D,
                    .rotary_dim = rot_dim,
                    .block_size = 16,
                    .rope_theta = mc.rope_theta,
                    .eps = mc.rms_norm_eps,
                    .kv_mode = @intFromEnum(self.cfg.kv_mode),
                };
                try self.device.submitKernelEx(self.q, self.k.qsa_prep, .{ sub_len, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, q_sys);
                try writeHostBuf(self.device, ws.d2h_descs, std.mem.sliceAsBytes(ws.host_d2h_descs[0..n_touched]));
                try self.device.submitCopyBatchAsync(self.q, ws.d2h_descs.va, 0, n_touched, null);
                try self.syncComputeQueue();

                for (ws.host_pinned_slots[0..n_touched]) |s| ws.pool.unpinSlot(s);
                sub_off += sub_len;
            }

            const use_sparse = (seq_len_total_i > eff_budget);
            if (!use_sparse) {
                // Phase B1 (dense): stage all logical blocks into VRAM working set, run attention, unpin.
                const num_blks: u32 = (seq_len_total_i + 15) / 16;
                for (0..num_blks) |bi_lb| ws.host_all_lbs[bi_lb] = @intCast(bi_lb);
                const miss_res = try ws.pool.buildMissBlitDescs(
                    seq_idx,
                    layer_idx,
                    ws.host_all_lbs[0..num_blks],
                    ws.host_pinned_slots[0..num_blks],
                    ws.host_h2d_descs,
                    true,
                );
                if (miss_res.miss_count > 0) {
                    try writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..miss_res.miss_count]));
                    try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(miss_res.miss_count), null);
                }

                const can_split = (len_i <= 4 and seq_len_total_i >= 128 and len_i <= self.max_split_toks);
                if (can_split) {
                    const n_splits: u32 = @min(@as(u32, 8), @max(@as(u32, 2), seq_len_total_i / 64));
                    const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
                        .q_va = self.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                        .kv_pool_va = kv_pool_va,
                        .block_table_va = ws_bt_va,
                        .sel_blocks_va = 0,
                        .sel_counts_va = 0,
                        .partial_ml_va = self.scratch.qsa_split_ml.va,
                        .partial_acc_va = self.scratch.qsa_split_acc.va,
                        .m_tokens = len_i,
                        .pos_start = it.pos_start,
                        .seq_len_total = seq_len_total_i,
                        .num_q_heads = h_q,
                        .num_kv_heads = h_kv,
                        .head_dim = D,
                        .block_size = 16,
                        .compress_ratio = i_comp,
                        .max_sel_blocks = max_sel,
                        .use_sparse = 0,
                        .num_splits = n_splits,
                        .attn_scale = attn_scale_qsa,
                        .kv_mode = @intFromEnum(self.cfg.kv_mode),
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn_split, .{ len_i, h_q, n_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, q_sys);
                    const qsa_red = abi.Hix2Qwen4QsaAttnReduceArgs{
                        .partial_ml_va = self.scratch.qsa_split_ml.va,
                        .partial_acc_va = self.scratch.qsa_split_acc.va,
                        .gate_va = self.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                        .out_va = self.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                        .m_tokens = len_i,
                        .num_q_heads = h_q,
                        .head_dim = D,
                        .num_splits = n_splits,
                    };
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn_reduce, .{ len_i, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_red), null, q_pipe);
                } else {
                    const qaa = abi.Hix2Qwen4QsaAttnArgs{
                        .q_va = self.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                        .gate_va = self.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                        .kv_pool_va = kv_pool_va,
                        .block_table_va = ws_bt_va,
                        .sel_blocks_va = 0,
                        .sel_counts_va = 0,
                        .out_va = self.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                        .m_tokens = len_i,
                        .pos_start = it.pos_start,
                        .seq_len_total = seq_len_total_i,
                        .num_q_heads = h_q,
                        .num_kv_heads = h_kv,
                        .head_dim = D,
                        .block_size = 16,
                        .compress_ratio = i_comp,
                        .max_sel_blocks = max_sel,
                        .use_sparse = 0,
                        .attn_scale = attn_scale_qsa,
                        .kv_mode = @intFromEnum(self.cfg.kv_mode),
                    };
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn, .{ len_i, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qaa), null, q_sys);
                }
                try self.syncComputeQueue();
                for (ws.host_pinned_slots[0..num_blks]) |s| ws.pool.unpinSlot(s);
                continue;
            }

            // Phase B2 (sparse): run top-k indexer once for the item, then GPU miss plan +
            // device-driven hix2_blit_batch + QSA attention per token, followed by tail warm-up.
            const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                .q_idx_va = self.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                .k_comp_va = it.sl.qsa_idx_k_comp[lw.sub_idx].va,
                .scores_scratch_va = self.scratch.qsa_scores.va + toff * qsa_score_stride * 4,
                .sel_blocks_va = self.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4,
                .sel_counts_va = self.scratch.qsa_sel_counts.va + toff * 4,
                .m_tokens = len_i,
                .pos_start = it.pos_start,
                .seq_len_total = seq_len_total_i,
                .idx_n_heads = i_h,
                .idx_head_dim = i_d,
                .compress_ratio = i_comp,
                .max_sel_blocks = max_sel,
                .idx_scale = idx_scale_qsa,
            };
            try self.device.submitKernelEx(self.q, self.k.qsa_idx_topk, .{ len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_sys);
            try self.syncComputeQueue();

            for (0..len_i) |t_us| {
                const t: u32 = @intCast(t_us);
                const tok_idx: u64 = toff + t;
                const p_t: u32 = it.pos_start + t;
                const tail_start: u32 = ((p_t + 1) / i_comp) * i_comp;
                const causal_end: u32 = @min(p_t + 1, seq_len_total_i);
                var n_tail_pinned: u32 = 0;

                if (tail_start < causal_end) {
                    const tail_lb0: u32 = tail_start / 16;
                    const tail_lb1: u32 = (causal_end - 1) / 16;
                    var tlb: u32 = tail_lb0;
                    while (tlb <= tail_lb1) : (tlb += 1) {
                        ws.host_all_lbs[n_tail_pinned] = tlb;
                        n_tail_pinned += 1;
                    }
                    const tail_res = try ws.pool.buildMissBlitDescs(
                        seq_idx,
                        layer_idx,
                        ws.host_all_lbs[0..n_tail_pinned],
                        ws.host_pinned_slots[0..n_tail_pinned],
                        ws.host_h2d_descs,
                        true,
                    );
                    if (tail_res.miss_count > 0) {
                        try writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..tail_res.miss_count]));
                        try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(tail_res.miss_count), null);
                        try self.syncComputeQueue();
                    }
                }

                const avail_unpinned = ws.pool.cfg.num_vram_slots -| @as(u32, @intCast(ws.pool.pinnedSlotCount()));
                const cap_res = @min(avail_unpinned, max_sel);
                const n_res = ws.pool.preallocFreeSlots(ws.host_reserved_slots[0..cap_res]);
                if (n_res > 0) {
                    try writeHostBuf(self.device, ws.free_slots, std.mem.sliceAsBytes(ws.host_reserved_slots[0..n_res]));
                }

                const mpa = abi.Hix2Qwen4QsaMissPlanArgs{
                    .sel_blocks_va = self.scratch.qsa_sel_blocks.va + tok_idx * @as(u64, max_sel) * 4,
                    .sel_count_va = self.scratch.qsa_sel_counts.va + tok_idx * 4,
                    .ram_to_vram_slot_va = ws.pool.residencyVa(),
                    .free_vram_slots_va = ws.free_slots.va,
                    .out_planned_vram_slots_va = ws.planned_slots.va,
                    .out_blit_descs_va = ws.h2d_descs.va,
                    .miss_count_va = ws.miss_count.va,
                    .ram_pool_va = ws.pool.ramPoolVa(),
                    .vram_pool_va = kv_pool_va,
                    .block_bytes = ws.pool.cfg.block_bytes,
                    .ram_base_slot = ram_base,
                    .max_blocks_per_seq = ws.pool.cfg.max_blocks_per_seq,
                    .max_sel_blocks = max_sel,
                    .max_free_slots = @intCast(n_res),
                    .comp_per_logical = cpl,
                    .reset_miss_count = 1,
                };
                try self.device.submitKernelEx(self.q, self.k.qsa_miss_plan, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mpa), null, q_sys);
                try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, ws.miss_count.va, @intCast(n_res), null);

                const qaa = abi.Hix2Qwen4QsaAttnArgs{
                    .q_va = self.scratch.qsa_q.va + tok_idx * @as(u64, h_q * D) * 2,
                    .gate_va = self.scratch.qsa_gate.va + tok_idx * @as(u64, h_q * D) * 2,
                    .kv_pool_va = kv_pool_va,
                    .block_table_va = ws_bt_va,
                    .sel_blocks_va = self.scratch.qsa_sel_blocks.va + tok_idx * @as(u64, max_sel) * 4,
                    .sel_counts_va = self.scratch.qsa_sel_counts.va + tok_idx * 4,
                    .out_va = self.scratch.qsa_attn_out.va + tok_idx * @as(u64, h_q * D) * 2,
                    .m_tokens = 1,
                    .pos_start = p_t,
                    .seq_len_total = seq_len_total_i,
                    .num_q_heads = h_q,
                    .num_kv_heads = h_kv,
                    .head_dim = D,
                    .block_size = 16,
                    .compress_ratio = i_comp,
                    .max_sel_blocks = max_sel,
                    .use_sparse = 1,
                    .attn_scale = attn_scale_qsa,
                    .kv_mode = @intFromEnum(self.cfg.kv_mode),
                };
                try self.device.submitKernelEx(self.q, self.k.qsa_attn, .{ 1, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qaa), null, q_sys);
                try self.syncComputeQueue();

                var miss_buf: [1]u32 = .{0};
                try readHostBuf(self.device, std.mem.sliceAsBytes(&miss_buf), ws.miss_count);
                var cnt_buf: [1]u32 = .{0};
                try self.device.copyD2H(std.mem.sliceAsBytes(&cnt_buf), self.scratch_arena.buf, self.scratch.qsa_sel_counts.offset + tok_idx * 4);
                const sel_cnt: usize = @min(@as(usize, cnt_buf[0]), @as(usize, max_sel));
                if (sel_cnt > 0) {
                    try self.device.copyD2H(
                        std.mem.sliceAsBytes(ws.host_sel_blocks[0..sel_cnt]),
                        self.scratch_arena.buf,
                        self.scratch.qsa_sel_blocks.offset + tok_idx * @as(u64, max_sel) * 4,
                    );
                    try readHostBuf(self.device, std.mem.sliceAsBytes(ws.host_planned_slots[0..sel_cnt]), ws.planned_slots);
                    for (0..sel_cnt) |si| {
                        ws.host_logical_blocks[si] = ws.host_sel_blocks[si] / cpl;
                    }
                }
                const used_miss: usize = miss_buf[0];
                if (used_miss > n_res) return error.OutOfMemory;
                try ws.pool.commitGpuMissPlan(
                    seq_idx,
                    layer_idx,
                    ws.host_logical_blocks[0..sel_cnt],
                    ws.host_planned_slots[0..sel_cnt],
                    ws.host_reserved_slots[0..n_res],
                    used_miss,
                    false,
                );
                for (ws.host_pinned_slots[0..n_tail_pinned]) |s| ws.pool.unpinSlot(s);
            }

            if (len_i > 1) {
                var t_first_sparse: u32 = len_i;
                for (0..len_i) |t_us| {
                    const t: u32 = @intCast(t_us);
                    const n_vis_q = (it.pos_start + t + 1) / i_comp;
                    const n_vis_tot = seq_len_total_i / i_comp;
                    const n_vis = @min(n_vis_q, n_vis_tot);
                    if (n_vis > max_sel) {
                        t_first_sparse = t;
                        break;
                    }
                }
                const tail_begin: u32 = len_i - @min(len_i, 512);
                const t_warm_start: u32 = @max(t_first_sparse, tail_begin);
                if (t_warm_start < len_i) {
                    const scratch_stride: u32 = seq_len_total_i / i_comp + 1;
                    const warm_comp_blks: u32 = @min((it.pos_start + t_warm_start + 1) / i_comp, seq_len_total_i / i_comp);
                    if (warm_comp_blks > 0) {
                        const warm_budget: u32 = @min(
                            @max(@as(u32, 1), ws.pool.cfg.num_vram_slots / 2),
                            @max(@as(u32, 1), max_sel / cpl),
                        );
                        const twa = abi.Hix2Qwen4QsaTailWarmupArgs{
                            .scores_va = self.scratch.qsa_scores.va + toff * qsa_score_stride * 4 + @as(u64, t_warm_start) * scratch_stride * 4,
                            .max_scores_scratch_va = ws.warm_max_scores.va,
                            .out_warm_blocks_va = ws.warm_blocks.va,
                            .out_warm_count_va = ws.warm_count.va,
                            .num_tail_tokens = len_i - t_warm_start,
                            .num_comp_blocks = warm_comp_blks,
                            .score_stride = scratch_stride,
                            .comp_per_logical = cpl,
                            .budget_blocks = warm_budget,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(self.q, self.k.qsa_tail_warmup, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&twa), null, q_sys);
                        try self.syncComputeQueue();

                        var wcnt_buf: [1]u32 = .{0};
                        try readHostBuf(self.device, std.mem.sliceAsBytes(&wcnt_buf), ws.warm_count);
                        const wcnt: usize = @min(@as(usize, wcnt_buf[0]), ws.host_all_lbs.len);
                        if (wcnt > 0) {
                            try readHostBuf(self.device, std.mem.sliceAsBytes(ws.host_all_lbs[0..wcnt]), ws.warm_blocks);
                            const n_wb = try ws.pool.applyPrefillTailWarmup(
                                seq_idx,
                                layer_idx,
                                ws.host_all_lbs[0..wcnt],
                                warm_budget,
                                ws.host_h2d_descs,
                            );
                            if (n_wb > 0) {
                                try writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..n_wb]));
                                try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(n_wb), null);
                                try self.syncComputeQueue();
                            }
                        }
                    }
                }
            }
        }
    }

    fn v5InputQuantMatches(a: V5WeightHandle, b: V5WeightHandle) bool {
        return a.desc0.k_cols == b.desc0.k_cols and
            a.desc0.rot_in == b.desc0.rot_in and
            a.desc0.col_off == b.desc0.col_off and
            a.desc0.inv_col_scale_va == b.desc0.inv_col_scale_va;
    }

    fn v5DenseUsesSplitK(vh: V5WeightHandle, m_tokens: u32) bool {
        if (m_tokens <= 4) return false;
        const d0 = vh.desc0;
        return hi2_v5.chooseV5SplitK(m_tokens, d0.r_total, d0.k_cols, hi2_v5.V5_SPLITK_MAX_ELEMS) > 1;
    }

    fn submitDense(self: *Qwen4Engine, x_va: u64, w_va: u64, out_va: u64, m_tokens: u32, n_rows: u32, k_cols: u32) !void {
        try self.submitDenseEx(x_va, w_va, out_va, m_tokens, n_rows, k_cols, q_pipe);
    }

    fn submitDenseEx(
        self: *Qwen4Engine,
        x_va: u64,
        w_va: u64,
        out_va: u64,
        m_tokens: u32,
        n_rows: u32,
        k_cols: u32,
        opts: hal.DispatchOpts,
    ) !void {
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
        try self.device.submitKernelEx(self.q, self.k.dense_gemv, .{ (n_rows + 1) / 2, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    fn submitV5FwhtQuant(
        self: *Qwen4Engine,
        x_va: u64,
        vh: V5WeightHandle,
        out_i8_va: u64,
        out_sc_va: u64,
        m_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const d0 = vh.desc0;
        const fq_args = abi.Hix2FwhtQuantI8Args{
            .x_va = x_va,
            .inv_col_scale_va = d0.inv_col_scale_va,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = out_i8_va,
            .out_sc_va = out_sc_va,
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
        try self.device.submitKernelEx(self.q, self.k.v5_fwht_quant, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null, opts);
    }

    fn submitV5DenseMatmul(
        self: *Qwen4Engine,
        x_i8_va: u64,
        x_sc_va: u64,
        vh: V5WeightHandle,
        out_va: u64,
        m_tokens: u32,
        out_stride: u32,
        out_f32: bool,
        opts: hal.DispatchOpts,
    ) !void {
        const d0 = vh.desc0;
        const g_r = (d0.r_total + 63) / 64;
        if (m_tokens <= 4) {
            const dv_args = abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_va,
                .x_sc_va = x_sc_va,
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
            try self.device.submitKernelEx(self.q, self.k.v5_gemv_a8, .{ g_r, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
            return;
        }
        const gx = (m_tokens + 31) / 32;
        const gy = (g_r + 3) / 4;
        const sk = hi2_v5.chooseV5SplitK(m_tokens, d0.r_total, d0.k_cols, hi2_v5.V5_SPLITK_MAX_ELEMS);
        const mm_args = abi.Hix2V5GemmA8Args{
            .x_i8_va = x_i8_va,
            .x_sc_va = x_sc_va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = vh.descs.va,
            .out_va = if (sk > 1) self.scratch.v5_splitk_partial.va else out_va,
            .pairs = m_tokens,
            .x_src_div = 1,
            .out_stride = if (sk > 1) d0.r_total else out_stride,
            .expert_mod = 1,
            .out_f32 = if (out_f32) 1 else 0,
            .split_k = sk,
        };
        if (sk > 1) {
            try self.device.submitKernelEx(self.q, self.k.v5_gemm_a8_splitk, .{ gx, gy, sk }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
            const red_args = abi.Hix2V5SplitKReduceArgs{
                .partial_va = self.scratch.v5_splitk_partial.va,
                .row_scale_va = d0.row_scale_va,
                .x_sc_va = x_sc_va,
                .out_va = out_va,
                .m_tokens = m_tokens,
                .r_total = d0.r_total,
                .out_stride = out_stride,
                .split_k = sk,
                .out_f32 = if (out_f32) 1 else 0,
                .pad = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.v5_splitk_reduce, .{ (d0.r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), null, q_pipe);
        } else {
            try self.device.submitKernelEx(self.q, self.k.v5_gemm_a8, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
        }
    }

    fn submitV5Unrot(
        self: *Qwen4Engine,
        vh: V5WeightHandle,
        out_va: u64,
        m_tokens: u32,
        out_stride: u32,
        out_f32: bool,
        opts: hal.DispatchOpts,
    ) !void {
        const d0 = vh.desc0;
        if (d0.rot_out <= 1) return;
        const eff_stride: u32 = if (out_stride == d0.r_total or m_tokens == 1) 0 else out_stride;
        const tiles_out = m_tokens * (d0.r_total >> 7);
        const u_args = abi.Hix2UnrotOut128Args{
            .in_va = out_va,
            .out_va = out_va,
            .m_tokens = m_tokens,
            .n_cols = d0.r_total,
            .row_off = d0.row_off,
            .seed = abi.HIX2_SEED_ROW,
            .is_f32 = if (out_f32) 1 else 0,
            .out_stride = eff_stride,
        };
        try self.device.submitKernelEx(self.q, self.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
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
        try self.submitV5FwhtQuant(x_va, vh, self.scratch.x_i8.va, self.scratch.x_sc.va, m_tokens, q_pipe);
        try self.submitV5DenseMatmul(self.scratch.x_i8.va, self.scratch.x_sc.va, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
        try self.submitV5Unrot(vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
    }

    fn dedupU32Into(src: []const u32, dst: []u32) usize {
        var bits: [4]u64 = .{ 0, 0, 0, 0 };
        var n: usize = 0;
        for (src) |v| {
            if (n >= dst.len) break;
            if (v < 256) {
                const w = v >> 6;
                const mask = @as(u64, 1) << @as(u6, @intCast(v & 63));
                if ((bits[w] & mask) != 0) continue;
                bits[w] |= mask;
            } else {
                var seen = false;
                for (dst[0..n]) |ex| {
                    if (ex == v) {
                        seen = true;
                        break;
                    }
                }
                if (seen) continue;
            }
            dst[n] = v;
            n += 1;
        }
        return n;
    }

    fn submitRoutedMoeTokenSlice(
        self: *Qwen4Engine,
        lw: *const LayerWeights,
        blk_in_va: u64,
        rids_va: u64,
        r_out_va: u64,
        m_tokens: u32,
        pairs: u32,
    ) !void {
        const mc = &self.w.mc;
        const H: u32 = mc.hidden_size;
        const top_k: u32 = mc.num_experts_per_tok;
        const n_exp: u32 = mc.n_routed_experts;
        const inter: u32 = mc.intermediate_size;
        const gr13: u32 = (2 * inter + 63) / 64;
        const gr2: u32 = (H + 63) / 64;
        const pair_q = lw.moe.w13.needs_pair_quant;
        const w13_x_src_div: u32 = if (pair_q) 1 else top_k;

        const fw13 = abi.Hix2FwhtQuantI8Args{
            .x_va = blk_in_va,
            .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
            .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
            .router_ids_va = if (pair_q) rids_va else 0,
            .out_i8_va = self.scratch.x_i8.va,
            .out_sc_va = self.scratch.x_sc.va,
            .n_rows = if (pair_q) pairs else m_tokens,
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
        try self.device.submitKernel(self.q, self.k.v5_fwht_quant, .{ if (pair_q) pairs else m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null);

        if (m_tokens == 1) {
            const gv13 = abi.Hix2V5GemvA8Args{
                .x_i8_va = self.scratch.x_i8.va,
                .x_sc_va = self.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .router_ids_va = rids_va,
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
                    .out_stride = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (pairs * ((2 * inter) >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur13), null);
            }

            const fw2 = abi.Hix2FwhtQuantI8Args{
                .x_va = self.scratch.gu.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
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
                .router_ids_va = rids_va,
                .out_va = r_out_va,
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
                .router_ids_va = rids_va,
                .sorted_ids_va = self.scratch.srt.va,
                .cta_info_va = self.scratch.cta.va,
                .num_ctas_va = self.scratch.ncta.va,
                .m_tokens = m_tokens,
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
                .split_k = 0,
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
                    .out_stride = 0,
                };
                try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (pairs * ((2 * inter) >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur13), null);
            }

            const fw2 = abi.Hix2FwhtQuantI8Args{
                .x_va = self.scratch.gu.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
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
                .out_va = r_out_va,
                .pairs = pairs,
                .x_src_div = 1,
                .out_stride = H,
                .expert_mod = n_exp,
                .out_f32 = 0,
                .split_k = 0,
            };
            try self.device.submitKernel(self.q, self.k.v5_gemm_a8, .{ moe_grid_x, (gr2 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null);
        }

        if (lw.moe.w2.desc0.rot_out > 1) {
            const ur2 = abi.Hix2UnrotOut128Args{
                .in_va = r_out_va,
                .out_va = r_out_va,
                .m_tokens = pairs,
                .n_cols = H,
                .row_off = lw.moe.w2.desc0.row_off,
                .seed = abi.HIX2_SEED_ROW,
                .is_f32 = 0,
                .out_stride = 0,
            };
            try self.device.submitKernel(self.q, self.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null);
        }
    }

    const SharedStage = enum {
        fwht_in,
        gate_up_mm,
        up_mm,
        gate_up_unrot,
        fwht_down,
        down_mm,
        down_unrot,
        done,
    };

    fn advanceSharedExpert(
        self: *Qwen4Engine,
        state: *SharedStage,
        moe: LayerMoeWeights,
        m: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const mc = &self.w.mc;
        const H: u32 = mc.hidden_size;
        const sh_inter: u32 = mc.shared_expert_intermediate_size;
        const up_matched = v5InputQuantMatches(moe.sh_gate, moe.sh_up);
        const up_i8_va = if (up_matched) self.scratch.sh_x_i8.va else self.scratch.aux_x_i8_0.va;
        const up_sc_va = if (up_matched) self.scratch.sh_x_sc.va else self.scratch.aux_x_sc_0.va;
        const sh_up_out_va = self.scratch.sh_gu.va + @as(u64, sh_inter) * 2;

        switch (state.*) {
            .fwht_in => {
                try self.submitV5FwhtQuant(self.scratch.blk_in.va, moe.sh_gate, self.scratch.sh_x_i8.va, self.scratch.sh_x_sc.va, m, opts);
                if (!up_matched) {
                    try self.submitV5FwhtQuant(self.scratch.blk_in.va, moe.sh_up, self.scratch.aux_x_i8_0.va, self.scratch.aux_x_sc_0.va, m, q_par);
                }
                state.* = .gate_up_mm;
            },
            .gate_up_mm => {
                const gate_sk = v5DenseUsesSplitK(moe.sh_gate, m);
                const up_sk = v5DenseUsesSplitK(moe.sh_up, m);
                if (gate_sk and up_sk) {
                    try self.submitV5DenseMatmul(self.scratch.sh_x_i8.va, self.scratch.sh_x_sc.va, moe.sh_gate, self.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                    state.* = .up_mm;
                } else {
                    if (gate_sk) {
                        // Launch non-splitk `sh_up` first (with `opts`) so `sh_gate` splitk overlaps it before `splitk_reduce` (`q_pipe`).
                        try self.submitV5DenseMatmul(up_i8_va, up_sc_va, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, opts);
                        try self.submitV5DenseMatmul(self.scratch.sh_x_i8.va, self.scratch.sh_x_sc.va, moe.sh_gate, self.scratch.sh_gu.va, m, 2 * sh_inter, false, q_par);
                    } else {
                        try self.submitV5DenseMatmul(self.scratch.sh_x_i8.va, self.scratch.sh_x_sc.va, moe.sh_gate, self.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                        try self.submitV5DenseMatmul(up_i8_va, up_sc_va, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, q_par);
                    }
                    state.* = if (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1) .gate_up_unrot else .fwht_down;
                }
            },
            .up_mm => {
                try self.submitV5DenseMatmul(up_i8_va, up_sc_va, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, opts);
                state.* = if (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1) .gate_up_unrot else .fwht_down;
            },
            .gate_up_unrot => {
                var used_first = false;
                if (moe.sh_gate.desc0.rot_out > 1) {
                    try self.submitV5Unrot(moe.sh_gate, self.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                    used_first = true;
                }
                if (moe.sh_up.desc0.rot_out > 1) {
                    try self.submitV5Unrot(moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, if (used_first) q_par else opts);
                }
                state.* = .fwht_down;
            },
            .fwht_down => {
                const fw_sh = abi.Hix2FwhtQuantI8Args{
                    .x_va = self.scratch.sh_gu.va,
                    .inv_col_scale_va = moe.sh_down.desc0.inv_col_scale_va,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = self.scratch.sh_x_i8.va,
                    .out_sc_va = self.scratch.sh_x_sc.va,
                    .n_rows = m,
                    .x_src_div = 1,
                    .expert_mod = 1,
                    .k_cols = sh_inter,
                    .rot_in = moe.sh_down.desc0.rot_in,
                    .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                    .gate_cap = 0.0,
                    .up_cap = 0.0,
                    .col_off = moe.sh_down.desc0.col_off,
                    .seed = abi.HIX2_SEED_COL,
                };
                try self.device.submitKernelEx(self.q, self.k.v5_fwht_quant, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_sh), null, opts);
                state.* = .down_mm;
            },
            .down_mm => {
                try self.submitV5DenseMatmul(self.scratch.sh_x_i8.va, self.scratch.sh_x_sc.va, moe.sh_down, self.scratch.sh_out.va, m, H, false, opts);
                state.* = if (moe.sh_down.desc0.rot_out > 1) .down_unrot else .done;
            },
            .down_unrot => {
                try self.submitV5Unrot(moe.sh_down, self.scratch.sh_out.va, m, H, false, opts);
                state.* = .done;
            },
            .done => {},
        }
    }

    fn submitRoutedMoeOverlapped(
        self: *Qwen4Engine,
        lw: *const LayerWeights,
        m_tokens: u32,
        pairs: u32,
        sh_state: *SharedStage,
    ) !void {
        const mc = &self.w.mc;
        const H: u32 = mc.hidden_size;
        const top_k: u32 = mc.num_experts_per_tok;
        const n_exp: u32 = mc.n_routed_experts;
        const inter: u32 = mc.intermediate_size;
        const gr13: u32 = (2 * inter + 63) / 64;
        const gr2: u32 = (H + 63) / 64;
        const pair_q = lw.moe.w13.needs_pair_quant;
        const w13_x_src_div: u32 = if (pair_q) 1 else top_k;

        const fw13 = abi.Hix2FwhtQuantI8Args{
            .x_va = self.scratch.blk_in.va,
            .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
            .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
            .router_ids_va = if (pair_q) self.scratch.rids.va else 0,
            .out_i8_va = self.scratch.x_i8.va,
            .out_sc_va = self.scratch.x_sc.va,
            .n_rows = if (pair_q) pairs else m_tokens,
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
        try self.device.submitKernelEx(self.q, self.k.v5_fwht_quant, .{ if (pair_q) pairs else m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null, q_pipe);

        if (m_tokens == 1) {
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);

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
            try self.device.submitKernelEx(self.q, self.k.v5_gemv_a8, .{ gr13, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv13), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);

            if (lw.moe.w13.desc0.rot_out > 1) {
                const ur13 = abi.Hix2UnrotOut128Args{
                    .in_va = self.scratch.gu.va,
                    .out_va = self.scratch.gu.va,
                    .m_tokens = pairs,
                    .n_cols = 2 * inter,
                    .row_off = lw.moe.w13.desc0.row_off,
                    .seed = abi.HIX2_SEED_ROW,
                    .is_f32 = 0,
                    .out_stride = 0,
                };
                try self.device.submitKernelEx(self.q, self.k.v5_unrot_out128, .{ (pairs * ((2 * inter) >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur13), null, q_pipe);
                try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);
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
            try self.device.submitKernelEx(self.q, self.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);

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
            try self.device.submitKernelEx(self.q, self.k.v5_gemv_a8, .{ gr2, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv2), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);
        } else {
            const sa = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = self.scratch.rids.va,
                .sorted_ids_va = self.scratch.srt.va,
                .cta_info_va = self.scratch.cta.va,
                .num_ctas_va = self.scratch.ncta.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = 32,
            };
            try self.device.submitKernelEx(self.q, self.k.moe_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, q_par);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);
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
                .split_k = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.v5_gemm_a8, .{ moe_grid_x, (gr13 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);

            if (lw.moe.w13.desc0.rot_out > 1) {
                const ur13 = abi.Hix2UnrotOut128Args{
                    .in_va = self.scratch.gu.va,
                    .out_va = self.scratch.gu.va,
                    .m_tokens = pairs,
                    .n_cols = 2 * inter,
                    .row_off = lw.moe.w13.desc0.row_off,
                    .seed = abi.HIX2_SEED_ROW,
                    .is_f32 = 0,
                    .out_stride = 0,
                };
                try self.device.submitKernelEx(self.q, self.k.v5_unrot_out128, .{ (pairs * ((2 * inter) >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur13), null, q_pipe);
                try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);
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
            try self.device.submitKernelEx(self.q, self.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);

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
                .split_k = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.v5_gemm_a8, .{ moe_grid_x, (gr2 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);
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
                .out_stride = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null, q_pipe);
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_par);
        }

        while (sh_state.* != .done) {
            try self.advanceSharedExpert(sh_state, lw.moe, m_tokens, q_pipe);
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
        try self.device.submitKernelEx(self.q, self.k.hc_norm, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null, q_pipe);

        const dsi = abi.Hix2Qwen4HcDownSiluInjArgs{
            .s_hat_va = self.scratch.s_hat.va,
            .down_w_va = hc.down.va,
            .inj_w_va = hc.inj.va,
            .hc_u_out_va = self.scratch.hc_u.va,
            .hc_inj_out_va = self.scratch.hc_inj.va,
            .m_tokens = m,
            .r_hc = R_hc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.hc_down_silu_inj, .{ (R_hc + HC + 1) / 2, m, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);

        const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
            .s_hat_va = self.scratch.s_hat.va,
            .hc_u_va = self.scratch.hc_u.va,
            .up_w_va = hc.up.va,
            .out_va = self.scratch.blk_in.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.hc_up_gate_mix, .{ (H + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm), null, q_pipe);
    }

    fn forwardMegakernelStep(self: *Qwen4Engine, it: BatchSeqItem, out_tok: *u32) !void {
        const mc = &self.w.mc;
        if (self.kv_pager) |*kp| {
            try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, 1);
            try kp.syncTablesToDevice(self.device, &self.state_arena);
        }

        const ng_eos: u32 = mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;
        const ple_dim: usize = mc.ple_embed_dim;
        const ple_e_stride: usize = pleEStrideBytes(1, ple_dim);
        var ple_buf_idx: u32 = 0;
        var ple_async_active = false;
        defer if (ple_async_active) {
            self.ple_worker.waitDone() catch {};
        };

        if (self.w.num_ple_layers > 0) {
            if (self.ple_worker.use_async) {
                const buf_idx = self.ple_buf_idx;
                self.ple_buf_idx ^= 1;
                ple_buf_idx = buf_idx;
                self.batch_ple_slices[0] = .{
                    .history_ptr = it.sl.history.items.ptr,
                    .history_len = it.sl.history.items.len,
                    .pos_start = it.pos_start,
                    .tok_off = 0,
                    .len = 1,
                };
                try self.ple_worker.startJob(buf_idx, 1, ple_e_stride, ng_eos, self.batch_ple_slices[0..1]);
                ple_async_active = true;
            } else {
                const rid_stride: usize = @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
                var n_disk: usize = 0;
                for (self.w.layers) |*lw| {
                    const pw = if (lw.ple) |*p| p else continue;
                    const n_ng_heads: usize = pw.ngram_offsets.len;
                    const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0..n_ng_heads];
                    const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0..ple_dim];
                    try ngram.computeNgramRowIdsFromHistory(
                        it.sl.history.items,
                        it.pos_start,
                        1,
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
                const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + ple_dim * 2;
                try self.scratch_arena.copyIn(self.device, self.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
            }
        }

        const mw = &(self.mega_worker.?);
        if (!mw.worker_active) {
            try mw.startWorker();
        }
        const seq_len_total: u32 = it.pos_start + 1;
        const use_sparse: bool = (seq_len_total > mc.indexer_budget);
        const step_seq = try mw.submitStep(
            it.tokens[0],
            it.pos_start,
            ple_buf_idx,
            @intCast(it.sl.slot_idx),
            use_sparse,
            mc.final_logit_softcapping,
        );
        const res = try mw.waitStep(step_seq);
        if (ple_async_active) {
            ple_async_active = false;
            try self.ple_worker.waitDone();
        }
        out_tok.* = res.token_id;
    }

    /// Runs a contiguous/ragged batch of `BatchSeqItem`s in a single weight pass.
    /// Token-independent layers run batched across all `sum(tokens.len)` tokens; the
    /// per-sequence stateful kernels (PLE conv, GDN conv+recurrence, QSA index/prep/attn,
    /// and final mixer/sampling) dispatch across disjoint state/slices in parallel.
    pub fn forwardBatch(
        self: *Qwen4Engine,
        items: []const BatchSeqItem,
        out_tokens: []u32,
    ) !void {
        if (items.len == 0 or items.len > self.cfg.max_active_seqs or out_tokens.len < items.len) {
            return error.InvalidBatchSize;
        }
        @memset(out_tokens[0..items.len], 0);

        if (self.cfg.enable_megakernel and
            self.mega_worker != null and
            items.len == 1 and
            items[0].tokens.len == 1 and
            items[0].do_sample and
            self.w.expert_pager == null and
            !(items[0].sampling.temperature > 0.0))
        {
            try self.forwardMegakernelStep(items[0], &out_tokens[0]);
            return;
        }
        self.stopMegaWorker();

        const mc = &self.w.mc;
        const max_seq: u32 = self.cfg.max_seq_len;
        var m_tot: u32 = 0;
        var n_sample: u32 = 0;
        for (items, 0..) |it, bi| {
            const len_i: u32 = @intCast(it.tokens.len);
            if (len_i == 0 or m_tot + len_i > self.cfg.max_chunk) return error.InvalidChunkSize;
            self.batch_tok_offs[bi] = m_tot;
            @memcpy(self.host_batch_toks[m_tot .. m_tot + len_i], it.tokens);
            m_tot += len_i;
            if (it.do_sample) {
                self.batch_sample_idx[n_sample] = @intCast(bi);
                n_sample += 1;
            }
        }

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
        const eff_budget: u32 = self.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        const qsa_score_stride: u64 = @as(u64, max_seq) / @as(u64, @max(@as(u32, 1), i_comp)) + 1;
        const top_k: u32 = mc.num_experts_per_tok;
        const n_exp: u32 = mc.n_routed_experts;
        const vocab_size: u32 = mc.vocab_size;
        const ng_eos: u32 = self.w.mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;
        const q_scale_gdn: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d_k))));
        const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
        const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));

        if (self.kv_pager) |*kp| {
            for (items) |it| {
                try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, it.tokens.len);
            }
            try kp.syncTablesToDevice(self.device, &self.state_arena);
        }

        try self.scratch_arena.copyIn(self.device, self.scratch.tok_ids, std.mem.sliceAsBytes(self.host_batch_toks[0..m_tot]));

        const ple_dim: usize = mc.ple_embed_dim;
        const ple_e_stride: usize = pleEStrideBytes(m_tot, ple_dim);
        var ple_e_base_va: u64 = self.scratch.ple_e.va;
        var ple_async_active = false;
        defer if (ple_async_active) {
            self.ple_worker.waitDone() catch {};
        };
        const ple_mode: u8 = if (self.w.num_ple_layers == 0)
            0
        else if (self.ple_worker.use_async)
            @as(u8, 1) + self.ple_buf_idx
        else
            3;

        if (self.w.num_ple_layers > 0) {
            if (self.ple_worker.use_async) {
                const buf_idx = self.ple_buf_idx;
                self.ple_buf_idx ^= 1;
                for (items, 0..) |it, bi| {
                    self.batch_ple_slices[bi] = .{
                        .history_ptr = it.sl.history.items.ptr,
                        .history_len = it.sl.history.items.len,
                        .pos_start = it.pos_start,
                        .tok_off = self.batch_tok_offs[bi],
                        .len = @intCast(it.tokens.len),
                    };
                }
                try self.ple_worker.startJob(buf_idx, m_tot, ple_e_stride, ng_eos, self.batch_ple_slices[0..items.len]);
                ple_async_active = true;
                ple_e_base_va = self.ple_worker.ple_stage_bufs[buf_idx].va;
            } else {
                const rid_stride: usize = @as(usize, m_tot) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
                var n_disk: usize = 0;
                for (self.w.layers) |*lw| {
                    const pw = if (lw.ple) |*p| p else continue;
                    const n_ng_heads: usize = pw.ngram_offsets.len;
                    const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m_tot) * n_ng_heads];
                    const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. @as(usize, m_tot) * ple_dim];
                    for (items, 0..) |it, bi| {
                        const it_rids = rids_slice[@as(usize, self.batch_tok_offs[bi]) * n_ng_heads ..][0 .. it.tokens.len * n_ng_heads];
                        try ngram.computeNgramRowIdsFromHistory(
                            it.sl.history.items,
                            it.pos_start,
                            it.tokens.len,
                            ng_eos,
                            mc.ngram_size,
                            mc.heads_per_ngram,
                            pw.layer_multipliers,
                            pw.ngram_vocab_sizes,
                            pw.ngram_offsets,
                            it_rids,
                        );
                    }
                    switch (pw.ngram_backing) {
                        .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                        .disk => |descs| {
                            self.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                            n_disk += 1;
                        },
                    }
                }
                if (n_disk > 0) try self.disk_ple_reader.?.gatherManyToF16(self.disk_ple_jobs[0..n_disk]);
                const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + @as(usize, m_tot) * ple_dim * 2;
                try self.scratch_arena.copyIn(self.device, self.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
            }
        }

        const can_use_graph = self.cfg.enable_graphs and self.w.expert_pager == null and self.qsa_ws == null and
            items.len > 0 and items.len <= GRAPH_MAX_BATCH and n_sample == items.len and
            blk: {
                for (items) |it| {
                    if (it.tokens.len != 1 or it.sl.slot_idx >= 256) break :blk false;
                }
                break :blk true;
            };
        var pos_arr: [GRAPH_MAX_BATCH]u32 = @splat(0);
        var rand_arr: [GRAPH_MAX_BATCH]f32 = @splat(0);
        var graph_replayed = false;
        var active_capture = false;
        var cap_entry: ?*Qwen4GraphEntry = null;
        errdefer if (active_capture) {
            self.device.endGraphCapture(self.q) catch {};
            if (cap_entry) |ce| {
                ce.graph.deinit();
                ce.valid = false;
            }
        };

        if (can_use_graph) {
            var g_key: Qwen4GraphKey = .{
                .n_seqs = @intCast(items.len),
                .ple_mode = ple_mode,
            };
            var split_tok_cursor_g: u32 = 0;
            for (items, 0..) |it, bi| {
                pos_arr[bi] = it.pos_start;
                g_key.slots[bi] = @intCast(it.sl.slot_idx);
                if (it.sampling.temperature > 0.0) {
                    g_key.sampling_mask |= @as(u16, 1) << @intCast(bi);
                    rand_arr[bi] = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count);
                    const mix = (@as(u64, @as(u32, @bitCast(it.sampling.temperature))) << 32) ^
                        (@as(u64, @as(u32, @bitCast(it.sampling.top_p))) << 16) ^
                        @as(u64, it.sampling.top_k);
                    g_key.sampling_sig = g_key.sampling_sig *% 0x9e3779b97f4a7c15 +% (mix ^ @as(u64, bi));
                }
                const seq_len_total_i: u32 = it.pos_start + 1;
                const use_sparse_i = (seq_len_total_i > eff_budget);
                if (use_sparse_i) g_key.sparse_mask |= @as(u16, 1) << @intCast(bi);
                const span_i: u32 = if (use_sparse_i) @min(seq_len_total_i, eff_budget) else seq_len_total_i;
                if (span_i >= 128 and split_tok_cursor_g + 1 <= self.max_split_toks) {
                    g_key.split_cnts[bi] = @intCast(@min(@as(u32, 8), @max(@as(u32, 2), span_i / 64)));
                    split_tok_cursor_g += 1;
                }
            }
            if (self.graph_cache.find(g_key)) |entry| {
                entry.graph.applyPatches(pos_arr[0..items.len], rand_arr[0..items.len]);
                try self.device.replayGraph(self.q, &entry.graph, self.sig);
                self.graph_hits += 1;
                graph_replayed = true;
            } else {
                cap_entry = try self.graph_cache.allocSlot(self.allocator, self.device, g_key);
                try self.device.beginGraphCapture(self.q, &cap_entry.?.graph);
                active_capture = true;
            }
        }

        if (!graph_replayed) {
        const em_args = abi.Hix2Qwen4EmbedInt8Args{
            .tok_ids_va = self.scratch.tok_ids.va,
            .row_i8_va = self.w.embed_row_i8.va,
            .row_scale_va = self.w.embed_row_scale.va,
            .out_f16_va = self.scratch.x.va,
            .m_tokens = m_tot,
            .hidden_size = H,
            .vocab_size = vocab_size,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.embed_int8, .{ m_tot, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, q_pipe);

        const exp_args = abi.Hix2Qwen4HcExpandArgs{
            .x_va = self.scratch.x.va,
            .out_va = self.scratch.s.va,
            .m_tokens = m_tot,
            .hidden_size = H,
            .hc_count = HC,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.hc_expand, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&exp_args), null, q_pipe);

        for (self.w.layers, 0..) |*lw, l| {
            // 1. Optional PLE
            if (lw.ple) |*pw| {
                const ple_e_va: u64 = ple_e_base_va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
                var key_opts = q_pipe;
                var val_opts = q_par;
                if (ple_async_active) {
                    const sig_p = self.ple_worker.ple_ready_sigs[lw.ple_idx];
                    const ready_val = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(sig_p.host_ptr.?))), .acquire);
                    if (active_capture or ready_val != 0) {
                        try self.device.submitBarrier(self.q, &.{sig_p}, null);
                    }
                    key_opts = .{ .barrier = true, .acquire = .system, .flush_doorbell = false };
                    val_opts = .{ .barrier = false, .acquire = .system, .flush_doorbell = false };
                }
                try self.submitDenseEx(ple_e_va, pw.key_proj.va, self.scratch.ple_key.va, m_tot, HCH, mc.ple_embed_dim, key_opts);
                try self.submitDenseEx(ple_e_va, pw.value_proj.va, self.scratch.ple_val.va, m_tot, H, mc.ple_embed_dim, val_opts);

                const pga = abi.Hix2Qwen4PleGateArgs{
                    .h_in_va = self.scratch.s.va,
                    .key_va = self.scratch.ple_key.va,
                    .value_va = self.scratch.ple_val.va,
                    .norm_key_w_va = pw.norm_key.va,
                    .norm_query_w_va = pw.norm_query.va,
                    .norm_conv_w_va = pw.norm_conv.va,
                    .gated_out_va = self.scratch.ple_gated.va,
                    .conv_in_out_va = self.scratch.ple_conv_in.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .hc_count = HC,
                    .eps = mc.rms_norm_eps,
                };
                try self.device.submitKernelEx(self.q, self.k.ple_gate, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pga), null, q_pipe);

                for (items, 0..) |it, bi| {
                    const row_off: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
                    const pca = abi.Hix2Qwen4PleConvAddArgs{
                        .h_io_va = self.scratch.s.va + row_off,
                        .gated_va = self.scratch.ple_gated.va + row_off,
                        .conv_in_va = self.scratch.ple_conv_in.va + row_off,
                        .conv_w_va = pw.conv1d.va,
                        .conv_state_io_va = it.sl.ple_conv_state[lw.ple_idx].va,
                        .m_tokens = @intCast(it.tokens.len),
                        .total_dim = HCH,
                        .kernel_size = mc.ple_conv_kernel_size,
                        .dilation = @max(@as(u32, 1), mc.ngram_size),
                        .update_state = 1,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(self.q, self.k.ple_conv_add, .{ HCH / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca), null, if (bi == 0) q_pipe else q_par);
                }
            }

            // 2. Attention mHC input -> GDN or QSA -> mHC combine
            try self.submitHcSublayerIn(lw.attn_hc, m_tot);

            switch (lw.attn) {
                .gdn => |*gw| {
                    const z_matched = v5InputQuantMatches(gw.qkv, gw.z);
                    const z_i8_va = if (z_matched) self.scratch.x_i8.va else self.scratch.aux_x_i8_0.va;
                    const z_sc_va = if (z_matched) self.scratch.x_sc.va else self.scratch.aux_x_sc_0.va;

                    // Wave G1: input FWHT quant(s) + dense in_proj_a + in_proj_b
                    try self.submitV5FwhtQuant(self.scratch.blk_in.va, gw.qkv, self.scratch.x_i8.va, self.scratch.x_sc.va, m_tot, q_pipe);
                    if (!z_matched) {
                        try self.submitV5FwhtQuant(self.scratch.blk_in.va, gw.z, self.scratch.aux_x_i8_0.va, self.scratch.aux_x_sc_0.va, m_tot, q_par);
                    }
                    try self.submitDenseEx(self.scratch.blk_in.va, gw.in_proj_a.va, self.scratch.gdn_a.va, m_tot, h_v, H, q_par);
                    try self.submitDenseEx(self.scratch.blk_in.va, gw.in_proj_b.va, self.scratch.gdn_b.va, m_tot, h_v, H, q_par);

                    // Wave G2: V5 matmuls for qkv and z
                    const qkv_sk = v5DenseUsesSplitK(gw.qkv, m_tot);
                    const z_sk = v5DenseUsesSplitK(gw.z, m_tot);
                    if (qkv_sk and z_sk) {
                        try self.submitV5DenseMatmul(self.scratch.x_i8.va, self.scratch.x_sc.va, gw.qkv, self.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_pipe);
                        try self.submitV5DenseMatmul(z_i8_va, z_sc_va, gw.z, self.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
                    } else if (qkv_sk) {
                        try self.submitV5DenseMatmul(z_i8_va, z_sc_va, gw.z, self.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
                        try self.submitV5DenseMatmul(self.scratch.x_i8.va, self.scratch.x_sc.va, gw.qkv, self.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_par);
                    } else {
                        try self.submitV5DenseMatmul(self.scratch.x_i8.va, self.scratch.x_sc.va, gw.qkv, self.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_pipe);
                        try self.submitV5DenseMatmul(z_i8_va, z_sc_va, gw.z, self.scratch.gdn_z.va, m_tot, vdim, false, q_par);
                    }

                    // Wave G3: unrot(qkv/z) + parallel per-sequence conv_silu
                    const qkv_rot = gw.qkv.desc0.rot_out > 1;
                    const z_rot = gw.z.desc0.rot_out > 1;
                    if (qkv_rot) {
                        try self.submitV5Unrot(gw.qkv, self.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_pipe);
                        if (z_rot) try self.submitV5Unrot(gw.z, self.scratch.gdn_z.va, m_tot, vdim, false, q_par);
                    } else if (z_rot) {
                        try self.submitV5Unrot(gw.z, self.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
                    }
                    const gca0_opts = if (!qkv_rot and z_rot) q_par else q_pipe;
                    for (items, 0..) |it, bi| {
                        const gca = abi.Hix2Qwen4GdnConvSiluArgs{
                            .qkv_io_va = self.scratch.gdn_qkv.va + @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2,
                            .conv_w_va = gw.conv1d.va,
                            .conv_state_io_va = it.sl.gdn_conv_state[lw.sub_idx].va,
                            .m_tokens = @intCast(it.tokens.len),
                            .channels = c_gdn,
                            .kernel_size = mc.linear_conv_kernel_dim,
                            .update_state = 1,
                        };
                        try self.device.submitKernelEx(self.q, self.k.gdn_conv_silu, .{ c_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null, if (bi == 0) gca0_opts else q_par);
                    }

                    // Wave G4a: parallel per-sequence VGPR-resident recurrence (8 row-tiles/head)
                    for (items, 0..) |it, bi| {
                        const toff: u64 = self.batch_tok_offs[bi];
                        const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                            .qkv_va = self.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                            .a_va = self.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                            .b_va = self.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                            .a_log_va = gw.a_log.va,
                            .dt_bias_va = gw.dt_bias.va,
                            .state_io_va = it.sl.gdn_rec_state[lw.sub_idx].va,
                            .y_raw_va = self.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                            .m_tokens = @intCast(it.tokens.len),
                            .num_k_heads = h_k,
                            .num_v_heads = h_v,
                            .head_dim = d_v,
                            .update_state = 1,
                            .eps = mc.rms_norm_eps,
                            .q_scale = q_scale_gdn,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(self.q, self.k.gdn_recurrence, .{ h_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, if (bi == 0) q_pipe else q_par);
                    }

                    // Wave G4b: batched norm+gate + output projection
                    const gna = abi.Hix2Qwen4GdnNormGateArgs{
                        .y_raw_va = self.scratch.gdn_y_raw.va,
                        .z_va = self.scratch.gdn_z.va,
                        .norm_w_va = gw.norm.va,
                        .out_va = self.scratch.gdn_out.va,
                        .m_tokens = m_tot,
                        .num_v_heads = h_v,
                        .head_dim = d_v,
                        .output_gate_type = @intFromEnum(mc.output_gate_type),
                        .eps = mc.rms_norm_eps,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(self.q, self.k.gdn_norm_gate, .{ h_v, m_tot, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gna), null, q_pipe);
                    try self.submitV5Dense(self.scratch.gdn_out.va, gw.out, self.scratch.sub_out.va, m_tot, H, false);
                },
                .qsa => |*qw| {
                    const k_match_q = v5InputQuantMatches(qw.q, qw.k);
                    const k_i8_va = if (k_match_q) self.scratch.x_i8.va else self.scratch.aux_x_i8_0.va;
                    const k_sc_va = if (k_match_q) self.scratch.x_sc.va else self.scratch.aux_x_sc_0.va;
                    const v_match_q = v5InputQuantMatches(qw.q, qw.v);
                    const v_match_k = (!k_match_q) and v5InputQuantMatches(qw.k, qw.v);
                    const v_i8_va = if (v_match_q) self.scratch.x_i8.va else if (v_match_k) self.scratch.aux_x_i8_0.va else self.scratch.aux_x_i8_1.va;
                    const v_sc_va = if (v_match_q) self.scratch.x_sc.va else if (v_match_k) self.scratch.aux_x_sc_0.va else self.scratch.aux_x_sc_1.va;

                    // Wave Q1: deduped input FWHT quant(s) + indexer projection
                    try self.submitV5FwhtQuant(self.scratch.blk_in.va, qw.q, self.scratch.x_i8.va, self.scratch.x_sc.va, m_tot, q_pipe);
                    if (!k_match_q) {
                        try self.submitV5FwhtQuant(self.scratch.blk_in.va, qw.k, self.scratch.aux_x_i8_0.va, self.scratch.aux_x_sc_0.va, m_tot, q_par);
                    }
                    if (!v_match_q and !v_match_k) {
                        try self.submitV5FwhtQuant(self.scratch.blk_in.va, qw.v, self.scratch.aux_x_i8_1.va, self.scratch.aux_x_sc_1.va, m_tot, q_par);
                    }
                    try self.submitDenseEx(self.scratch.blk_in.va, qw.idx_qk.va, self.scratch.qsa_idx_qk.va, m_tot, (i_h + 1) * i_d, H, q_par);

                    // Wave Q2: Q, K, V matmuls + parallel per-sequence qsa_idx_prep
                    var splitk_busy = false;
                    const q_sk = v5DenseUsesSplitK(qw.q, m_tot);
                    const k_sk = v5DenseUsesSplitK(qw.k, m_tot);
                    const v_sk = v5DenseUsesSplitK(qw.v, m_tot);
                    try self.submitV5DenseMatmul(self.scratch.x_i8.va, self.scratch.x_sc.va, qw.q, self.scratch.qsa_q_gate.va, m_tot, h_q * 2 * D, false, q_pipe);
                    splitk_busy = q_sk;
                    const k_opts = if (k_sk and splitk_busy) q_pipe else q_par;
                    try self.submitV5DenseMatmul(k_i8_va, k_sc_va, qw.k, self.scratch.qsa_k.va, m_tot, h_kv * D, false, k_opts);
                    if (k_sk) splitk_busy = true;
                    const v_opts = if (v_sk and splitk_busy) q_pipe else q_par;
                    try self.submitV5DenseMatmul(v_i8_va, v_sc_va, qw.v, self.scratch.qsa_v.va, m_tot, h_kv * D, false, v_opts);

                    for (items, 0..) |it, bi| {
                        const toff: u64 = self.batch_tok_offs[bi];
                        const len_i: u32 = @intCast(it.tokens.len);
                        const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
                            .qk_idx_va = self.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
                            .q_ln_w_va = qw.idx_q_ln.va,
                            .k_ln_w_va = qw.idx_k_ln.va,
                            .q_out_va = self.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                            .k_raw_ring_va = it.sl.qsa_idx_k_ring[lw.sub_idx].va,
                            .k_comp_va = it.sl.qsa_idx_k_comp[lw.sub_idx].va,
                            .m_tokens = len_i,
                            .pos_start = it.pos_start,
                            .idx_n_heads = i_h,
                            .idx_head_dim = i_d,
                            .compress_ratio = i_comp,
                            .rotary_dim = rot_dim,
                            .rope_theta = mc.rope_theta,
                            .eps = mc.rms_norm_eps,
                        };
                        try self.device.submitKernelEx(self.q, self.k.qsa_idx_prep, .{ len_i, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
                        if (active_capture) try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                    }

                    // Wave Q3: any needed unrots for Q/K/V + parallel per-sequence qsa_idx_ring_commit
                    var q3_first = true;
                    if (qw.q.desc0.rot_out > 1) {
                        try self.submitV5Unrot(qw.q, self.scratch.qsa_q_gate.va, m_tot, h_q * 2 * D, false, q_pipe);
                        q3_first = false;
                    }
                    if (qw.k.desc0.rot_out > 1) {
                        try self.submitV5Unrot(qw.k, self.scratch.qsa_k.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
                        q3_first = false;
                    }
                    if (qw.v.desc0.rot_out > 1) {
                        try self.submitV5Unrot(qw.v, self.scratch.qsa_v.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
                        q3_first = false;
                    }
                    for (items, 0..) |it, bi| {
                        const toff: u64 = self.batch_tok_offs[bi];
                        const len_i: u32 = @intCast(it.tokens.len);
                        const rc_ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
                            .qk_idx_va = self.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
                            .q_ln_w_va = qw.idx_q_ln.va,
                            .k_ln_w_va = qw.idx_k_ln.va,
                            .q_out_va = self.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                            .k_raw_ring_va = it.sl.qsa_idx_k_ring[lw.sub_idx].va,
                            .k_comp_va = it.sl.qsa_idx_k_comp[lw.sub_idx].va,
                            .m_tokens = len_i,
                            .pos_start = it.pos_start,
                            .idx_n_heads = i_h,
                            .idx_head_dim = i_d,
                            .compress_ratio = i_comp,
                            .rotary_dim = rot_dim,
                            .rope_theta = mc.rope_theta,
                            .eps = mc.rms_norm_eps,
                        };
                        try self.device.submitKernelEx(self.q, self.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rc_ipa), null, if (q3_first and bi == 0) q_pipe else q_par);
                        if (active_capture) try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                    }

                    if (self.qsa_ws) |*ws| {
                        try self.runQsaLayerWorkingSet(ws, lw.*, qw.*, items);
                    } else {
                    const kp = &(self.kv_pager.?);
                    const qsa_kv_va = kp.kv_pool_slices[lw.sub_idx].va;
                    const max_blks_per_seq: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);

                    // Wave Q4: parallel per-sequence qsa_prep || qsa_idx_topk
                    for (items, 0..) |it, bi| {
                        const toff: u64 = self.batch_tok_offs[bi];
                        const len_i: u32 = @intCast(it.tokens.len);
                        const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                            @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
                        const qpa = abi.Hix2Qwen4QsaPrepArgs{
                            .q_gate_va = self.scratch.qsa_q_gate.va + toff * @as(u64, h_q * 2 * D) * 2,
                            .k_va = self.scratch.qsa_k.va + toff * @as(u64, h_kv * D) * 2,
                            .v_va = self.scratch.qsa_v.va + toff * @as(u64, h_kv * D) * 2,
                            .q_norm_w_va = qw.q_norm.va,
                            .k_norm_w_va = qw.k_norm.va,
                            .q_out_va = self.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                            .gate_out_va = self.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                            .kv_pool_va = qsa_kv_va,
                            .block_table_va = qsa_bt_va,
                            .m_tokens = len_i,
                            .pos_start = it.pos_start,
                            .num_q_heads = h_q,
                            .num_kv_heads = h_kv,
                            .head_dim = D,
                            .rotary_dim = rot_dim,
                            .block_size = 16,
                            .rope_theta = mc.rope_theta,
                            .eps = mc.rms_norm_eps,
                            .kv_mode = @intFromEnum(self.cfg.kv_mode),
                        };
                        try self.device.submitKernelEx(self.q, self.k.qsa_prep, .{ len_i, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, if (bi == 0) q_pipe else q_par);
                        if (active_capture) try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "pos_start"), .pos_u32);

                        const seq_len_total_i: u32 = it.pos_start + len_i;
                        if (seq_len_total_i > eff_budget) {
                            const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                                .q_idx_va = self.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                                .k_comp_va = it.sl.qsa_idx_k_comp[lw.sub_idx].va,
                                .scores_scratch_va = self.scratch.qsa_scores.va + toff * qsa_score_stride * 4,
                                .sel_blocks_va = self.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4,
                                .sel_counts_va = self.scratch.qsa_sel_counts.va + toff * 4,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .seq_len_total = seq_len_total_i,
                                .idx_n_heads = i_h,
                                .idx_head_dim = i_d,
                                .compress_ratio = i_comp,
                                .max_sel_blocks = max_sel,
                                .idx_scale = idx_scale_qsa,
                            };
                            try self.device.submitKernelEx(self.q, self.k.qsa_idx_topk, .{ len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_par);
                            if (active_capture) {
                                try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                                try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                            }
                        }
                    }

                    // Wave Q5: Parallel per-sequence split-KV or single-pass QSA attention
                    var split_offs: [128]u32 = undefined;
                    var split_cnts: [128]u32 = undefined;
                    var split_tok_cursor: u32 = 0;
                    var any_split = false;
                    var q5_first = true;
                    const split_ml_tok_bytes: u64 = @as(u64, h_q) * 8 * 2 * 4;
                    const split_acc_tok_bytes: u64 = @as(u64, h_q) * 8 * @as(u64, D) * 4;

                    for (items, 0..) |it, bi| {
                        const toff: u64 = self.batch_tok_offs[bi];
                        const len_i: u32 = @intCast(it.tokens.len);
                        const seq_len_total_i: u32 = it.pos_start + len_i;
                        const use_sparse_i: u32 = if (seq_len_total_i > eff_budget) 1 else 0;
                        const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                            @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
                        const span_i: u32 = if (use_sparse_i != 0) @min(seq_len_total_i, eff_budget) else seq_len_total_i;
                        const can_split = (len_i <= 4 and span_i >= 128 and bi < split_offs.len and split_tok_cursor + len_i <= self.max_split_toks);
                        if (can_split) {
                            const n_splits: u32 = @min(@as(u32, 8), @max(@as(u32, 2), span_i / 64));
                            const soff = split_tok_cursor;
                            split_offs[bi] = soff;
                            split_cnts[bi] = n_splits;
                            split_tok_cursor += len_i;
                            any_split = true;

                            const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
                                .q_va = self.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                .kv_pool_va = qsa_kv_va,
                                .block_table_va = qsa_bt_va,
                                .sel_blocks_va = if (use_sparse_i != 0) self.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                                .sel_counts_va = if (use_sparse_i != 0) self.scratch.qsa_sel_counts.va + toff * 4 else 0,
                                .partial_ml_va = self.scratch.qsa_split_ml.va + @as(u64, soff) * split_ml_tok_bytes,
                                .partial_acc_va = self.scratch.qsa_split_acc.va + @as(u64, soff) * split_acc_tok_bytes,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .seq_len_total = seq_len_total_i,
                                .num_q_heads = h_q,
                                .num_kv_heads = h_kv,
                                .head_dim = D,
                                .block_size = 16,
                                .compress_ratio = i_comp,
                                .max_sel_blocks = max_sel,
                                .use_sparse = use_sparse_i,
                                .num_splits = n_splits,
                                .attn_scale = attn_scale_qsa,
                                .kv_mode = @intFromEnum(self.cfg.kv_mode),
                                .pad = 0,
                            };
                            try self.device.submitKernelEx(self.q, self.k.qsa_attn_split, .{ len_i, h_q, n_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, if (q5_first) q_pipe else q_par);
                            if (active_capture) {
                                try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "pos_start"), .pos_u32);
                                try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "seq_len_total"), .seq_len_u32);
                            }
                            q5_first = false;
                        } else {
                            if (bi < split_cnts.len) split_cnts[bi] = 0;
                            const qaa = abi.Hix2Qwen4QsaAttnArgs{
                                .q_va = self.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                .gate_va = self.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                                .kv_pool_va = qsa_kv_va,
                                .block_table_va = qsa_bt_va,
                                .sel_blocks_va = if (use_sparse_i != 0) self.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                                .sel_counts_va = if (use_sparse_i != 0) self.scratch.qsa_sel_counts.va + toff * 4 else 0,
                                .out_va = self.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .seq_len_total = seq_len_total_i,
                                .num_q_heads = h_q,
                                .num_kv_heads = h_kv,
                                .head_dim = D,
                                .block_size = 16,
                                .compress_ratio = i_comp,
                                .max_sel_blocks = max_sel,
                                .use_sparse = use_sparse_i,
                                .attn_scale = attn_scale_qsa,
                                .kv_mode = @intFromEnum(self.cfg.kv_mode),
                            };
                            try self.device.submitKernelEx(self.q, self.k.qsa_attn, .{ len_i, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qaa), null, if (q5_first) q_pipe else q_par);
                            if (active_capture) {
                                try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "pos_start"), .pos_u32);
                                try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "seq_len_total"), .seq_len_u32);
                            }
                            q5_first = false;
                        }
                    }
                    if (any_split) {
                        var first_red = true;
                        for (items, 0..) |it, bi| {
                            if (bi >= split_cnts.len or split_cnts[bi] == 0) continue;
                            const toff: u64 = self.batch_tok_offs[bi];
                            const len_i: u32 = @intCast(it.tokens.len);
                            const soff = split_offs[bi];
                            const n_splits = split_cnts[bi];
                            const qsa_red = abi.Hix2Qwen4QsaAttnReduceArgs{
                                .partial_ml_va = self.scratch.qsa_split_ml.va + @as(u64, soff) * split_ml_tok_bytes,
                                .partial_acc_va = self.scratch.qsa_split_acc.va + @as(u64, soff) * split_acc_tok_bytes,
                                .gate_va = self.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                                .out_va = self.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                                .m_tokens = len_i,
                                .num_q_heads = h_q,
                                .head_dim = D,
                                .num_splits = n_splits,
                            };
                            try self.device.submitKernelEx(self.q, self.k.qsa_attn_reduce, .{ len_i, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_red), null, if (first_red) q_pipe else q_par);
                            first_red = false;
                        }
                    }
                    }
                    try self.submitV5Dense(self.scratch.qsa_attn_out.va, qw.o, self.scratch.sub_out.va, m_tot, H, false);
                },
            }

            const attn_ca = abi.Hix2Qwen4HcCombineArgs{
                .s_io_va = self.scratch.s.va,
                .sublayer_out_va = self.scratch.sub_out.va,
                .inj_logits_va = self.scratch.hc_inj.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try self.device.submitKernelEx(self.q, self.k.hc_combine, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&attn_ca), null, q_pipe);

            // 3. MoE mHC input -> Overlapped Routed MoE + Shared Expert -> Fused MoE+HC Combine
            try self.submitHcSublayerIn(lw.mlp_hc, m_tot);

            const pairs: u32 = m_tot * top_k;
            const ra = abi.Hix2Qwen4RouterTopk8Args{
                .x_va = self.scratch.blk_in.va,
                .gate_w_va = lw.moe.gate.va,
                .out_ids_va = self.scratch.rids.va,
                .out_weights_va = self.scratch.rwts.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                .pad = 0,
            };

            var sh_state: SharedStage = .fwht_in;
            var use_per_tok_fallback = false;
            if (self.w.expert_pager) |*ep| {
                try self.device.submitKernelEx(self.q, self.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
                const want_lookahead = self.cfg.moe_lookahead and (m_tot == 1) and (l + 1 < self.w.layers.len);
                if (want_lookahead) {
                    const pra = abi.Hix2Qwen4RouterTopk8Args{
                        .x_va = self.scratch.blk_in.va,
                        .gate_w_va = self.w.layers[l + 1].moe.gate.va,
                        .out_ids_va = self.scratch.pred_rids.va,
                        .out_weights_va = self.scratch.pred_rwts.va,
                        .m_tokens = 1,
                        .hidden_size = H,
                        .num_experts = n_exp,
                        .top_k = top_k,
                        .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(self.q, self.k.router_topk8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pra), null, q_par);
                }
                try self.device.submitBarrier(self.q, &.{}, self.sig);
                try self.device.waitSignal(self.q, self.sig, 10_000_000_000);

                try self.device.copyD2H(std.mem.sliceAsBytes(self.host_rids[0..pairs]), self.scratch_arena.buf, self.scratch.rids.offset);
                if (want_lookahead) {
                    try self.device.copyD2H(std.mem.sliceAsBytes(self.host_pred_rids[0..top_k]), self.scratch_arena.buf, self.scratch.pred_rids.offset);
                }

                const uniq_n = dedupU32Into(self.host_rids[0..pairs], self.host_uniq_eids);
                if (uniq_n <= ep.layerVramSlots(l)) {
                    try ep.prepareLayerExperts(l, self.host_uniq_eids[0..uniq_n], self.q);
                    if (want_lookahead) {
                        try ep.prefetchLayerExperts(l + 1, self.host_pred_rids[0..top_k]);
                    }
                } else {
                    use_per_tok_fallback = true;
                }
            } else {
                try self.device.submitKernelEx(self.q, self.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
                try self.advanceSharedExpert(&sh_state, lw.moe, m_tot, q_par);
            }

            if (use_per_tok_fallback) {
                var ep = &(self.w.expert_pager.?);
                for (0..m_tot) |ti| {
                    const tok_rids = self.host_rids[@as(usize, @intCast(ti)) * top_k ..][0..top_k];
                    const u_tok = dedupU32Into(tok_rids, self.host_uniq_eids);
                    try ep.prepareLayerExperts(l, self.host_uniq_eids[0..u_tok], self.q);
                    const blk_ti_va = self.scratch.blk_in.va + @as(u64, ti) * H * 2;
                    const rids_ti_va = self.scratch.rids.va + @as(u64, ti) * top_k * 4;
                    const rout_ti_va = self.scratch.r_out.va + @as(u64, ti) * top_k * H * 2;
                    try self.submitRoutedMoeTokenSlice(lw, blk_ti_va, rids_ti_va, rout_ti_va, 1, top_k);
                    try self.device.submitBarrier(self.q, &.{}, self.sig);
                    try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
                }
                while (sh_state != .done) {
                    try self.advanceSharedExpert(&sh_state, lw.moe, m_tot, q_pipe);
                }
            } else {
                try self.submitRoutedMoeOverlapped(lw, m_tot, pairs, &sh_state);
            }

            const mhca = abi.Hix2Qwen4MoeHcCombineArgs{
                .x_va = self.scratch.blk_in.va,
                .routed_outs_va = self.scratch.r_out.va,
                .shared_out_va = self.scratch.sh_out.va,
                .shared_gate_w_va = lw.moe.sh_gate_w.va,
                .router_wts_va = self.scratch.rwts.va,
                .inj_logits_va = self.scratch.hc_inj.va,
                .s_io_va = self.scratch.s.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .top_k = top_k,
                .hc_count = HC,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.moe_hc_combine, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhca), null, q_pipe);
        }

        if (n_sample == 0) {
            try self.device.submitBarrier(self.q, &.{}, self.sig);
            try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
            if (self.w.expert_pager) |*ep| ep.unpinAllLayers();
            if (ple_async_active) {
                ple_async_active = false;
                try self.ple_worker.waitDone();
            }
            return;
        }

        // Final hyper-connection mixer on sampled last tokens -> batched lm_head -> parallel sampling/argmax
        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const last_tok: u64 = @as(u64, self.batch_tok_offs[bi]) + @as(u64, itLastOffset(items[bi].tokens.len));
            const last_s_va: u64 = self.scratch.s.va + last_tok * @as(u64, HCH) * 2;
            const out_hat_va: u64 = self.scratch.s_hat.va + @as(u64, s_idx) * @as(u64, HCH) * 2;
            const f_na = abi.Hix2Qwen4HcNormArgs{
                .x_va = last_s_va,
                .weight_va = self.w.final_hc_norm.va,
                .out_va = out_hat_va,
                .m_tokens = 1,
                .hidden_size = H,
                .hc_count = HC,
                .eps = mc.rms_norm_eps,
            };
            try self.device.submitKernelEx(self.q, self.k.hc_norm, .{ 1, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, if (s_idx == 0) q_pipe else q_par);
        }

        const f_dsi = abi.Hix2Qwen4HcDownSiluInjArgs{
            .s_hat_va = self.scratch.s_hat.va,
            .down_w_va = self.w.final_hc_down.va,
            .inj_w_va = 0,
            .hc_u_out_va = self.scratch.hc_u.va,
            .hc_inj_out_va = 0,
            .m_tokens = n_sample,
            .r_hc = R_hc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.hc_down_silu_inj, .{ (R_hc + 1) / 2, n_sample, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&f_dsi), null, q_pipe);

        const f_ugm = abi.Hix2Qwen4HcUpGateMixArgs{
            .s_hat_va = self.scratch.s_hat.va,
            .hc_u_va = self.scratch.hc_u.va,
            .up_w_va = self.w.final_hc_up.va,
            .out_va = self.scratch.final_h.va,
            .m_tokens = n_sample,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.hc_up_gate_mix, .{ (H + 3) / 4, n_sample, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&f_ugm), null, q_pipe);

        try self.submitV5Dense(self.scratch.final_h.va, self.w.lm_head, self.scratch.logits.va, n_sample, vocab_size, true);

        const use_two_stage = (vocab_size >= 4096);
        const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
        var any_two_stage = false;

        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const it = items[bi];
            const logits_va_i: u64 = self.scratch.logits.va + @as(u64, s_idx) * @as(u64, vocab_size) * 4;
            const out_tok_va_i: u64 = self.scratch.out_tok.va + @as(u64, s_idx) * 4;
            const s1_opts = if (s_idx == 0) q_pipe else q_par;

            if (it.sampling.temperature > 0.0) {
                const sm_args = abi.Hix2SampleLogitsArgs{
                    .logits_va = logits_va_i,
                    .out_tok_va = out_tok_va_i,
                    .vocab_size = vocab_size,
                    .top_k = it.sampling.top_k,
                    .softcap = mc.final_logit_softcapping,
                    .temperature = it.sampling.temperature,
                    .top_p = it.sampling.top_p,
                    .rand_u01 = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count),
                };
                try self.device.submitKernelEx(self.q, self.k.sample_logits, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sm_args), null, s1_opts);
                if (active_capture) try cap_entry.?.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
            } else if (use_two_stage) {
                any_two_stage = true;
                const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = logits_va_i,
                    .part_val_va = self.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = self.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(self.q, self.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, s1_opts);
            } else {
                const am_args = abi.Hix2SoftcapArgmaxArgs{
                    .logits_va = logits_va_i,
                    .out_tok_va = out_tok_va_i,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(self.q, self.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, s1_opts);
            }
        }
        if (any_two_stage) {
            var first_s2 = true;
            for (0..n_sample) |s_idx| {
                const bi = self.batch_sample_idx[s_idx];
                if (items[bi].sampling.temperature > 0.0) continue;
                const out_tok_va_i: u64 = self.scratch.out_tok.va + @as(u64, s_idx) * 4;
                const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = self.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = self.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                    .out_tok_va = out_tok_va_i,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.device.submitKernelEx(self.q, self.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (first_s2) q_pipe else q_par);
                first_s2 = false;
            }
        }
        if (active_capture) {
            try self.device.endGraphCapture(self.q);
            active_capture = false;
            cap_entry.?.graph.applyPatches(pos_arr[0..items.len], rand_arr[0..items.len]);
            try self.device.replayGraph(self.q, &cap_entry.?.graph, self.sig);
            self.graph_captures += 1;
        } else {
            try self.device.submitBarrier(self.q, &.{}, self.sig);
        }
        } // end if (!graph_replayed)
        try self.device.waitSignal(self.q, self.sig, 10_000_000_000);
        if (self.w.expert_pager) |*ep| ep.unpinAllLayers();
        if (ple_async_active) {
            ple_async_active = false;
            try self.ple_worker.waitDone();
        }

        try self.device.copyD2H(
            std.mem.sliceAsBytes(self.host_batch_out_toks[0..n_sample]),
            self.scratch_arena.buf,
            self.scratch.out_tok.offset,
        );
        for (0..n_sample) |s_idx| {
            out_tokens[self.batch_sample_idx[s_idx]] = self.host_batch_out_toks[s_idx];
        }
    }

    inline fn itLastOffset(len: usize) usize {
        return len - 1;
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
        var out_tok: [1]u32 = .{0};
        const item = [_]BatchSeqItem{.{
            .sl = sl,
            .tokens = tokens,
            .pos_start = pos_start,
            .do_sample = do_sample,
            .sampling = sampling,
        }};
        try self.forwardBatch(&item, &out_tok);
        return out_tok[0];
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

    fn activeSlotCount(self: *const Qwen4Engine) usize {
        var n: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) n += 1;
        }
        return n;
    }

    fn freeSnapSlot(self: *Qwen4Engine, ss_idx: u32) void {
        const idx: usize = @intCast(ss_idx);
        if (idx >= self.snaps.len) return;
        if (self.snaps[idx].used) {
            self.snaps[idx].snap.deinit(self.allocator);
            self.snaps[idx].used = false;
            self.snaps[idx].last_used_seq = 0;
        }
    }

    fn allocOrRecycleSnapSlot(self: *Qwen4Engine) ?u32 {
        for (self.snaps, 0..) |*ss, i| {
            if (!ss.used) return @intCast(i);
        }
        var lru_idx: usize = 0;
        var min_seq: u64 = std.math.maxInt(u64);
        for (self.snaps, 0..) |*ss, i| {
            if (ss.used and ss.last_used_seq < min_seq) {
                min_seq = ss.last_used_seq;
                lru_idx = i;
            }
        }
        if (min_seq == std.math.maxInt(u64)) return null;
        if (self.radix) |*rt| rt.detachSnapshotSlot(@intCast(lru_idx));
        self.freeSnapSlot(@intCast(lru_idx));
        return @intCast(lru_idx);
    }

    fn evictRadixLru(self: *Qwen4Engine, min_blocks_needed: usize) usize {
        if (min_blocks_needed == 0) return 0;
        const rt = if (self.radix) |*r| r else return 0;
        const kp = if (self.kv_pager) |*k| k else return 0;
        var demoted: usize = 0;
        if (self.kv_offload) |*kvo| {
            demoted = rt.demoteLruToOffload(kp, kvo, min_blocks_needed) catch 0;
            if (demoted > 0) self.total_kv_offload_demotions += demoted;
        }
        const rem_needed = min_blocks_needed -| demoted;
        if (rem_needed == 0) return demoted;

        var rel_snaps = std.ArrayList(u32).empty;
        defer rel_snaps.deinit(self.allocator);
        const st_opt: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| kvo else null;
        const target_free = kp.freeBlocksRemaining(0) + rem_needed;
        var freed_blocks = rt.evictLruWithSnapsEx(kp, st_opt, rem_needed, &rel_snaps, self.allocator, false);
        while (kp.freeBlocksRemaining(0) < target_free) {
            const extra = rt.evictLruWithSnapsEx(kp, st_opt, 1, &rel_snaps, self.allocator, true);
            if (extra == 0) break;
            freed_blocks += extra;
        }
        if (freed_blocks > 0) {
            for (rel_snaps.items) |ss_idx| self.freeSnapSlot(ss_idx);
            self.total_radix_evictions += freed_blocks;
        }
        return demoted + freed_blocks;
    }

    fn preemptSlot(self: *Qwen4Engine, slot_idx: usize) !void {
        var sl = &self.slots[slot_idx];
        if (!sl.in_use) return;

        const num_blocks: usize = if (sl.processed_pos > 0)
            (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE
        else
            0;

        var can_live_swap = (self.kv_offload != null and self.kv_pager != null and self.radix != null and sl.processed_pos > 0 and num_blocks > 0);
        if (can_live_swap) {
            const kvo = &(self.kv_offload.?);
            kvo.pollCompletions();
            if (kvo.freeRamSlots() + kvo.freeDiskSlots() < num_blocks) can_live_swap = false;
        }

        if (can_live_swap) {
            const kp = &(self.kv_pager.?);
            const rt = &(self.radix.?);
            const kvo = &(self.kv_offload.?);

            var snap = try Qwen4PrefixSnapshot.saveFromSlot(self, sl, sl.processed_pos);
            errdefer snap.deinit(self.allocator);

            var swapped_kv = try kvo.offloadSeqToRam(self.allocator, kp, rt.trackedLayers(), sl.slot_idx, num_blocks);
            errdefer kvo.freeSwappedSeq(self.allocator, &swapped_kv);

            const empty_prompt = try self.allocator.alloc(u32, 0);
            errdefer self.allocator.free(empty_prompt);

            var sw = Qwen4SwappedState{
                .num_blocks = num_blocks,
                .prompt_len = sl.prompt_len,
                .processed_pos = sl.processed_pos,
                .generated_count = sl.generated_count,
                .cached_prefix_len = sl.cached_prefix_len,
                .history = sl.history,
                .swapped_kv = swapped_kv,
                .snap = snap,
            };
            sl.history = .empty;
            errdefer {
                sl.history = sw.history;
                sw.history = .empty;
            }

            try self.waiting.insert(self.allocator, 0, .{
                .req_id = sl.req_id,
                .prompt_tokens = empty_prompt,
                .sampling = sl.sampling,
                .eos_token_id = sl.eos_token_id,
                .swapped = sw,
            });
            sl.in_use = false;
            sl.req_id = 0;
            sl.prompt_len = 0;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            sl.cached_prefix_len = 0;
            self.total_preemptions += 1;
            self.total_seq_swaps_out += 1;
            return;
        }

        const combined = try self.allocator.dupe(u32, sl.history.items);
        errdefer self.allocator.free(combined);

        var next_samp = sl.sampling;
        if (sl.generated_count < next_samp.max_tokens) {
            next_samp.max_tokens -= sl.generated_count;
        } else {
            next_samp.max_tokens = 1;
        }

        try self.waiting.insert(self.allocator, 0, .{
            .req_id = sl.req_id,
            .prompt_tokens = combined,
            .sampling = next_samp,
            .eos_token_id = sl.eos_token_id,
        });
        if (self.kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
        if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(sl.slot_idx));
        sl.history.clearRetainingCapacity();
        sl.in_use = false;
        sl.req_id = 0;
        sl.prompt_len = 0;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        sl.cached_prefix_len = 0;
        self.total_preemptions += 1;
    }

    fn ensureKvBudgetForSlot(self: *Qwen4Engine, min_free_blocks: usize, exclude_slot: ?usize) !bool {
        const kp = if (self.kv_pager) |*k| k else return true;
        if (min_free_blocks == 0) return true;
        var free_now = kp.freeBlocksRemaining(0);
        if (free_now >= min_free_blocks) return true;

        _ = self.evictRadixLru(min_free_blocks - free_now);
        free_now = kp.freeBlocksRemaining(0);
        if (free_now >= min_free_blocks) return true;

        while (free_now < min_free_blocks) {
            var victim: ?usize = null;
            var i: usize = self.slots.len;
            while (i > 0) {
                i -= 1;
                if (exclude_slot != null and exclude_slot.? == i) continue;
                const sl = &self.slots[i];
                if (!sl.in_use) continue;
                if (sl.processed_pos >= sl.prompt_len) {
                    victim = i;
                    break;
                }
                if (victim == null) victim = i;
            }
            const v_idx = victim orelse return false;
            try self.preemptSlot(v_idx);
            _ = self.evictRadixLru(min_free_blocks -| kp.freeBlocksRemaining(0));
            free_now = kp.freeBlocksRemaining(0);
        }
        return true;
    }

    fn captureRadixPrefix(self: *Qwen4Engine, sl: *Qwen4SeqSlot) !void {
        if (sl.processed_pos <= sl.cached_prefix_len) return;
        if (sl.processed_pos % RadixMod.BLOCK_SIZE != 0) return;
        if (sl.history.items.len < sl.processed_pos) return;
        const rt = if (self.radix) |*r| r else return;
        const kp = if (self.kv_pager) |*k| k else return;

        const prefix_toks = sl.history.items[0..sl.processed_pos];
        const existing = rt.matchPrefix(prefix_toks);
        if (existing.matched_tokens == sl.processed_pos and existing.snapshot_tokens == sl.processed_pos) {
            if (existing.snapshot_slot) |old_ss| {
                self.snap_lru_clock += 1;
                if (old_ss < self.snaps.len and self.snaps[old_ss].used) {
                    self.snaps[old_ss].last_used_seq = self.snap_lru_clock;
                }
                sl.cached_prefix_len = sl.processed_pos;
                return;
            }
        }

        const ss = self.allocOrRecycleSnapSlot() orelse return;
        self.snaps[ss].snap = try Qwen4PrefixSnapshot.saveFromSlot(self, sl, sl.processed_pos);
        self.snaps[ss].used = true;
        self.snap_lru_clock += 1;
        self.snaps[ss].last_used_seq = self.snap_lru_clock;
        errdefer self.freeSnapSlot(ss);

        _ = try rt.insertFromSeq(kp, sl.slot_idx, prefix_toks, ss);
        sl.cached_prefix_len = sl.processed_pos;
    }

    pub fn cancelRequest(self: *Qwen4Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |*wr, i| {
            if (wr.req_id == req_id) {
                if (wr.swapped) |*sw| self.freeSwappedState(sw);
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
                if (self.kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
                if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(sl.slot_idx));
                sl.in_use = false;
                sl.prompt_len = 0;
                sl.processed_pos = 0;
                sl.generated_count = 0;
                sl.cached_prefix_len = 0;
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

            if (self.kv_pager) |*kp| {
                const need_blks: usize = if (self.waiting.items[0].swapped) |*sw|
                    sw.num_blocks + 1
                else blk: {
                    const peek_tok = self.waiting.items[0].prompt_tokens;
                    if (self.radix) |*rt| {
                        const probe_end = if (peek_tok.len > 1) peek_tok.len - 1 else peek_tok.len;
                        _ = rt.matchPrefix(peek_tok[0..probe_end]);
                    }
                    const full_blks = (peek_tok.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                    break :blk @max(@as(usize, 1), full_blks);
                };
                var free_now = kp.freeBlocksRemaining(0);
                if (free_now < need_blks) {
                    _ = self.evictRadixLru(need_blks - free_now);
                    free_now = kp.freeBlocksRemaining(0);
                }
                if (free_now < need_blks and self.activeSlotCount() > 0) break;
            }

            var wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);
            self.stopMegaWorker();

            if (wr.swapped) |*sw| {
                errdefer self.freeSwappedState(sw);
                if (self.kv_offload != null and self.kv_pager != null and self.radix != null) {
                    const kvo = &(self.kv_offload.?);
                    const kp = &(self.kv_pager.?);
                    const rt = &(self.radix.?);
                    try kvo.restoreSeqFromRam(self.allocator, kp, rt.trackedLayers(), self.q, sl.slot_idx, &sw.swapped_kv);
                }
                try sw.snap.restoreToSlot(self, sl);
                sw.snap.deinit(self.allocator);

                sl.history.deinit(self.allocator);
                sl.history = sw.history;
                sw.history = .empty;
                sl.in_use = true;
                sl.req_id = wr.req_id;
                sl.sampling = wr.sampling;
                sl.eos_token_id = wr.eos_token_id;
                sl.prompt_len = sw.prompt_len;
                sl.processed_pos = sw.processed_pos;
                sl.generated_count = sw.generated_count;
                sl.cached_prefix_len = sw.cached_prefix_len;
                self.total_seq_swaps_in += 1;
                continue;
            }

            var start_pos: usize = 0;
            if (self.radix) |*rt| {
                if (self.kv_pager) |*kp| {
                    if (wr.prompt_tokens.len > 1) {
                        const probe_len = wr.prompt_tokens.len - 1;
                        const probe = rt.matchPrefix(wr.prompt_tokens[0..probe_len]);
                        if (probe.snapshot_slot != null and probe.snapshot_tokens > 0 and probe.snapshot_tokens <= probe_len) {
                            const max_blks = probe.snapshot_tokens / RadixMod.BLOCK_SIZE;
                            const m_res = if (self.kv_offload) |*kvo| blk: {
                                if (max_blks > kp.freeBlocksRemaining(0)) {
                                    _ = try self.ensureKvBudgetForSlot(max_blks, sl.slot_idx);
                                }
                                const prom_before = kvo.stats.promotions_h2d;
                                const res = try rt.bindPrefixWithOffload(kp, kvo, self.q, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], max_blks);
                                self.total_kv_offload_promotions += kvo.stats.promotions_h2d - prom_before;
                                break :blk res;
                            } else try rt.bindPrefixToSeq(kp, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens]);

                            if (m_res.snapshot_slot) |ss| {
                                if (m_res.snapshot_tokens > 0 and m_res.snapshot_tokens <= probe_len and ss < self.snaps.len and self.snaps[ss].used) {
                                    try self.snaps[ss].snap.restoreToSlot(self, sl);
                                    self.snap_lru_clock += 1;
                                    self.snaps[ss].last_used_seq = self.snap_lru_clock;
                                    if (m_res.matched_tokens > m_res.snapshot_tokens) {
                                        kp.truncateSequence(sl.slot_idx, m_res.snapshot_tokens);
                                    }
                                    start_pos = m_res.snapshot_tokens;
                                    self.total_radix_hits += 1;
                                    self.total_prefill_tokens_saved += start_pos;
                                } else if (m_res.matched_tokens > 0) {
                                    kp.freeSequence(sl.slot_idx);
                                }
                            } else if (m_res.matched_tokens > 0) {
                                kp.freeSequence(sl.slot_idx);
                            }
                        }
                    }
                }
            }
            if (start_pos == 0) try self.zeroSlotState(sl);

            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = start_pos;
            sl.generated_count = 0;
            sl.cached_prefix_len = start_pos;
        }
    }

    pub fn step(self: *Qwen4Engine) !bool {
        try self.admitWaiting();

        var budget: usize = @intCast(self.cfg.max_chunk);
        var n_cand: usize = 0;

        // Pass 1: prioritize decoding sequences (1 token each -> maximizes batch utilization).
        for (self.slots) |*sl| {
            if (!sl.in_use or sl.processed_pos < sl.prompt_len) continue;
            if (budget < 1) break;
            self.batch_cands[n_cand] = .{
                .slot_idx = sl.slot_idx,
                .req_id = sl.req_id,
                .pos_start = @intCast(sl.processed_pos),
                .len = 1,
                .is_decode = true,
                .is_last = false,
                .do_sample = true,
                .sampling = sl.sampling,
            };
            n_cand += 1;
            budget -= 1;
        }

        // Pass 2: fill remaining token budget with ragged prefill chunks.
        for (self.slots) |*sl| {
            if (!sl.in_use or sl.processed_pos >= sl.prompt_len) continue;
            if (budget == 0) break;
            const rem = sl.prompt_len - sl.processed_pos;
            const chunk_len = @min(budget, rem);
            const is_last = (sl.processed_pos + chunk_len == sl.prompt_len);
            const want_tok = is_last and sl.sampling.max_tokens > 0;
            self.batch_cands[n_cand] = .{
                .slot_idx = sl.slot_idx,
                .req_id = sl.req_id,
                .pos_start = @intCast(sl.processed_pos),
                .len = @intCast(chunk_len),
                .is_decode = false,
                .is_last = is_last,
                .do_sample = want_tok,
                .sampling = sl.sampling,
            };
            n_cand += 1;
            budget -= chunk_len;
        }

        if (n_cand == 0) return false;

        // Reserve and eagerly claim KV blocks for each candidate so later items see true free count.
        var kv_ok_count: usize = 0;
        for (self.batch_cands[0..n_cand]) |c| {
            const sl = &self.slots[c.slot_idx];
            if (!sl.in_use or sl.req_id != c.req_id) continue;
            if (self.kv_pager) |*kp| {
                const cur_blks = (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (sl.processed_pos + c.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try self.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) continue;
                }
                if (!sl.in_use or sl.req_id != c.req_id) continue;
                try kp.ensureRangeAllLayers(sl.slot_idx, sl.processed_pos, c.len);
            }
            self.batch_cands[kv_ok_count] = c;
            kv_ok_count += 1;
        }

        // Re-filter surviving candidates (an earlier preemption in the loop above may have swapped one out).
        var n_batch: usize = 0;
        for (self.batch_cands[0..kv_ok_count]) |c| {
            const sl = &self.slots[c.slot_idx];
            if (!sl.in_use or sl.req_id != c.req_id) continue;
            const toks = if (c.is_decode)
                sl.history.items[sl.history.items.len - 1 .. sl.history.items.len]
            else
                sl.history.items[sl.processed_pos .. sl.processed_pos + c.len];
            self.batch_items[n_batch] = .{
                .sl = sl,
                .tokens = toks,
                .pos_start = c.pos_start,
                .do_sample = c.do_sample,
                .sampling = c.sampling,
            };
            self.batch_cands[n_batch] = c;
            n_batch += 1;
        }
        if (n_batch == 0) {
            self.stopMegaWorker();
            return false;
        }

        try self.forwardBatch(self.batch_items[0..n_batch], self.host_batch_out_toks[0..n_batch]);

        for (self.batch_cands[0..n_batch], 0..) |c, bi| {
            const sl = &self.slots[c.slot_idx];
            sl.processed_pos += c.len;
            if (!c.is_decode) {
                self.total_prefill_tokens_computed += c.len;
                try self.captureRadixPrefix(sl);
                if (c.is_last) {
                    if (sl.sampling.max_tokens == 0) {
                        try self.deltas.append(self.allocator, .{
                            .req_id = sl.req_id,
                            .token_id = 0,
                            .finished = true,
                            .finish_reason = "length",
                            .prompt_tokens = sl.prompt_len,
                            .completion_tokens = 0,
                        });
                        if (self.kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
                        if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(sl.slot_idx));
                        sl.in_use = false;
                        sl.cached_prefix_len = 0;
                        self.total_requests_completed += 1;
                    } else {
                        try self.recordGeneratedToken(sl, self.host_batch_out_toks[bi]);
                    }
                }
            } else {
                self.total_decode_steps += 1;
                if (self.cfg.decode_snapshot_interval > 0 and (sl.processed_pos - sl.prompt_len) % self.cfg.decode_snapshot_interval == 0) {
                    try self.captureRadixPrefix(sl);
                }
                try self.recordGeneratedToken(sl, self.host_batch_out_toks[bi]);
            }
        }
        var any_active = self.waiting.items.len > 0;
        if (!any_active) {
            for (self.slots) |sl| {
                if (sl.in_use) {
                    any_active = true;
                    break;
                }
            }
        }
        if (!any_active) self.stopMegaWorker();
        return true;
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
            if (self.kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
            if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(sl.slot_idx));
            sl.in_use = false;
            sl.cached_prefix_len = 0;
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
            .kv_blocks_free = if (self.kv_pager) |*kp| kp.freeBlocksRemaining(0) else if (self.qsa_ws) |*ws| ws.pool.freeSlotCount() else 0,
            .kv_blocks_total = if (self.kv_pager) |*kp| kp.blocks_per_layer else if (self.qsa_ws) |*ws| ws.pool.cfg.num_vram_slots else 0,
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_preemptions = self.total_preemptions,
            .total_radix_evictions = self.total_radix_evictions,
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
        const self: *Qwen4Engine = @ptrCast(@alignCast(ptr));
        self.clearRadixCache();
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

test "Qwen4 QSA ABI struct sizes and int8_per32 KV sizing" {
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(abi.Hix2Qwen4QsaPrepArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(abi.Hix2Qwen4QsaIdxPrepArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(abi.Hix2Qwen4QsaIdxTopkArgs));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(abi.Hix2Qwen4QsaAttnArgs));
    try std.testing.expectEqual(@as(usize, 112), @sizeOf(abi.Hix2Qwen4QsaAttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2Qwen4QsaAttnReduceArgs));

    const default_cfg = Qwen4EngineConfig{};
    try std.testing.expectEqual(KvPagerMod.KvCacheMode.fp16, default_cfg.kv_mode);

    const fp16_blk = KvPagerMod.bytesPerBlock(.fp16, 2, 256, 16);
    const i8_blk = KvPagerMod.bytesPerBlock(.int8_per32, 2, 256, 16);
    try std.testing.expectEqual(@as(usize, 32 * 1024), fp16_blk);
    try std.testing.expectEqual(@as(usize, 18 * 1024), i8_blk);
    try std.testing.expectEqual(@as(usize, 180 * 1024), 10 * i8_blk);
    try std.testing.expectEqual(@as(usize, 45 * 4096), 10 * i8_blk);

    const mc = qwen4_cfg.defaultModelConfig();
    const fp16_slot = computePerSlotStateBytes(&mc, 40, 30, 10, 1024, .fp16);
    const i8_slot = computePerSlotStateBytes(&mc, 40, 30, 10, 1024, .int8_per32);
    try std.testing.expectEqual(10 * 64 * (fp16_blk - i8_blk), fp16_slot - i8_slot);

    var store = try KvOffloadMod.KvOffloadStore.init(std.testing.allocator, null, null, .{
        .block_bytes = i8_blk,
        .num_tracked_layers = 10,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    try std.testing.expectEqual(@as(usize, 180 * 1024), store.slot_bytes);
}

test "Qwen4 QSA int8_per32 host quant-dequant cosine similarity >= 0.995" {
    const D: usize = 256;
    var src: [D]f32 = undefined;
    var rec: [D]i8 = undefined;
    var scales: [D / 32]f32 = undefined;
    var zeros: [D / 32]f32 = undefined;
    for (0..D) |i| {
        const x = @sin(@as(f32, @floatFromInt(i)) * 0.173) * 1.4 + @cos(@as(f32, @floatFromInt(i)) * 0.041) * 0.35;
        src[i] = @floatCast(@as(f16, @floatCast(x)));
    }
    for (0..D / 32) |g| {
        var lo: f32 = src[g * 32];
        var hi: f32 = src[g * 32];
        for (1..32) |j| {
            lo = @min(lo, src[g * 32 + j]);
            hi = @max(hi, src[g * 32 + j]);
        }
        const z_f16: f16 = @floatCast(0.5 * (lo + hi));
        const s_f16: f16 = @floatCast(@max((hi - lo) / 254.0, 1.0e-6));
        zeros[g] = @floatCast(z_f16);
        scales[g] = @floatCast(s_f16);
        for (0..32) |j| {
            const qf = @round((src[g * 32 + j] - zeros[g]) / scales[g]);
            rec[g * 32 + j] = @intFromFloat(std.math.clamp(qf, -127.0, 127.0));
        }
    }
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..D) |i| {
        const g = i / 32;
        const a: f64 = src[i];
        const b: f64 = @as(f64, @floatFromInt(rec[i])) * scales[g] + zeros[g];
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const cos_sim = dot / (@sqrt(na) * @sqrt(nb));
    try std.testing.expect(cos_sim >= 0.995);
}
