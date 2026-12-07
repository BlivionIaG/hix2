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
const p2p_tp = @import("../../sched/p2p_tp.zig");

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
    dense_gemm_128x128: hal.KernelDesc,
    dense_gemm_64x128: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    softcap_argmax_val: hal.KernelDesc,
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
    return loadQwen4KernelsForDev(allocator, io, device, hsaco_dir, 0);
}

pub fn loadQwen4KernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
) !Qwen4Kernels {
    const hc_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_hc.hsaco");
    const ple_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_ple.hsaco");
    const gdn_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_gdn.hsaco");
    const qsa_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa.hsaco");
    const qsa_ws_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa_ws.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const v5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco");
    const pa8_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_prefill_a8.hsaco");
    const mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_megakernel.hsaco");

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
        .dense_gemm_128x128 = try device.getKernel(dgemm_mod, "hix2_dense_gemm_128x128"),
        .dense_gemm_64x128 = try device.getKernel(dgemm_mod, "hix2_dense_gemm_64x128"),
        .softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32"),
        .softcap_argmax_val = try device.getKernel(common_mod, "hix2_softcap_argmax_val_f32"),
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

pub const Qwen4ShardingPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    // GDN
    h_k_local: u32,
    h_v_local: u32,
    d_k: u32,
    d_v: u32,
    k_dim_local: u32,
    v_dim_local: u32,
    c_gdn_local: u32,
    gdn_q_row_off: u32,
    gdn_k_row_off: u32,
    gdn_v_row_off: u32,
    gdn_z_row_off: u32,
    gdn_out_k_lo: u32,
    gdn_hv_lo: u32,
    // QSA
    h_q_local: u32,
    h_kv_local: u32,
    d_qsa: u32,
    shard_qsa_kv: bool,
    qsa_q_rows_local: u32,
    qsa_q_row_off: u32,
    qsa_kv_rows_local: u32,
    qsa_kv_row_off: u32,
    qsa_o_k_lo: u32,
    qsa_o_k_slice: u32,
    // MoE
    inter_local: u32,
    moe_w13_part_off: u32,
    moe_w2_k_lo: u32,
    sh_inter_local: u32,
    moe_sh_off: u32,
    // LM head
    vocab_start: u32,
    vocab_local: u32,
    lm_block_lo: u32,
    lm_block_hi: u32,

    pub fn computeVocabShard(vocab_size: u32, tp_world: u32, tp_rank: u32, rot_out: u16) !struct {
        vocab_start: u32,
        vocab_local: u32,
        block_lo: u32,
        block_hi: u32,
    } {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_rank >= tp_world or vocab_size == 0) return error.InvalidTpRank;
        if (tp_world == 1) {
            return .{
                .vocab_start = 0,
                .vocab_local = vocab_size,
                .block_lo = 0,
                .block_hi = (vocab_size + 63) / 64,
            };
        }
        const row_align: u32 = @max(@as(u32, 64), @as(u32, rot_out));
        const raw_chunk: u32 = (vocab_size + tp_world - 1) / tp_world;
        const vocab_chunk: u32 = std.mem.alignForward(u32, raw_chunk, row_align);
        const v_start: u32 = @min(vocab_size, tp_rank * vocab_chunk);
        const v_local: u32 = @min(vocab_chunk, vocab_size - v_start);
        if (v_local == 0) return error.InvalidTpWorld;
        if (rot_out > 1 and ((v_start % rot_out) != 0 or (v_local % rot_out) != 0)) {
            return error.InvalidRowSlice;
        }
        return .{
            .vocab_start = v_start,
            .vocab_local = v_local,
            .block_lo = v_start / 64,
            .block_hi = (v_start + v_local + 63) / 64,
        };
    }

    pub fn init(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32) !Qwen4ShardingPlan {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_rank >= tp_world) return error.InvalidTpRank;

        const h_k: u32 = mc.linear_num_key_heads;
        const d_k: u32 = mc.linear_key_head_dim;
        const h_v: u32 = mc.linear_num_value_heads;
        const d_v: u32 = mc.linear_value_head_dim;
        const h_q: u32 = mc.num_attention_heads;
        const h_kv: u32 = mc.num_key_value_heads;
        const d_qsa: u32 = mc.head_dim;
        const inter: u32 = mc.intermediate_size;
        const sh_inter: u32 = mc.shared_expert_intermediate_size;

        if ((h_k % tp_world) != 0 or (h_v % tp_world) != 0 or (h_q % tp_world) != 0 or
            (inter % tp_world) != 0 or (sh_inter % tp_world) != 0)
        {
            return error.InvalidTpWorld;
        }

        const h_k_loc = h_k / tp_world;
        const h_v_loc = h_v / tp_world;
        const k_dim_loc = h_k_loc * d_k;
        const v_dim_loc = h_v_loc * d_v;
        const c_gdn_loc = 2 * k_dim_loc + v_dim_loc;

        const h_q_loc = h_q / tp_world;
        const shard_qsa_kv = (tp_world > 1) and ((h_kv % tp_world) == 0);
        const h_kv_loc = if (shard_qsa_kv) h_kv / tp_world else h_kv;
        const qsa_q_rows_loc = h_q_loc * 2 * d_qsa;
        const qsa_kv_rows_loc = h_kv_loc * d_qsa;
        const qsa_o_k_slice = h_q_loc * d_qsa;

        const inter_loc = inter / tp_world;
        const sh_inter_loc = sh_inter / tp_world;

        if (tp_world > 1) {
            if ((k_dim_loc % 64) != 0 or (v_dim_loc % 64) != 0 or (c_gdn_loc % 256) != 0 or
                (qsa_q_rows_loc % 64) != 0 or (qsa_kv_rows_loc % 64) != 0 or
                (inter_loc % 64) != 0 or (sh_inter_loc % 64) != 0)
            {
                return error.InvalidTpWorld;
            }
        }

        const lm = try computeVocabShard(mc.vocab_size, tp_world, tp_rank, mc.hi2_rot_out);
        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .h_k_local = h_k_loc,
            .h_v_local = h_v_loc,
            .d_k = d_k,
            .d_v = d_v,
            .k_dim_local = k_dim_loc,
            .v_dim_local = v_dim_loc,
            .c_gdn_local = c_gdn_loc,
            .gdn_q_row_off = tp_rank * k_dim_loc,
            .gdn_k_row_off = h_k * d_k + tp_rank * k_dim_loc,
            .gdn_v_row_off = 2 * h_k * d_k + tp_rank * v_dim_loc,
            .gdn_z_row_off = tp_rank * v_dim_loc,
            .gdn_out_k_lo = tp_rank * v_dim_loc,
            .gdn_hv_lo = tp_rank * h_v_loc,
            .h_q_local = h_q_loc,
            .h_kv_local = h_kv_loc,
            .d_qsa = d_qsa,
            .shard_qsa_kv = shard_qsa_kv,
            .qsa_q_rows_local = qsa_q_rows_loc,
            .qsa_q_row_off = tp_rank * qsa_q_rows_loc,
            .qsa_kv_rows_local = qsa_kv_rows_loc,
            .qsa_kv_row_off = if (shard_qsa_kv) tp_rank * qsa_kv_rows_loc else 0,
            .qsa_o_k_lo = tp_rank * qsa_o_k_slice,
            .qsa_o_k_slice = qsa_o_k_slice,
            .inter_local = inter_loc,
            .moe_w13_part_off = tp_rank * inter_loc,
            .moe_w2_k_lo = tp_rank * inter_loc,
            .sh_inter_local = sh_inter_loc,
            .moe_sh_off = tp_rank * sh_inter_loc,
            .vocab_start = lm.vocab_start,
            .vocab_local = lm.vocab_local,
            .lm_block_lo = lm.block_lo,
            .lm_block_hi = lm.block_hi,
        };
    }
};

fn computeWeightVramBytes(entries: []const hix2pack.Hix2PackEntry, n_routed_experts: u32, offload_moe: bool) usize {
    return computeWeightVramBytesTp(entries, n_routed_experts, offload_moe, 1, false);
}

fn isEntryShardedForTp(name: []const u8, shard_qsa_kv: bool) bool {
    if (std.mem.eql(u8, name, "lm_head.hi2v5blob")) return true;
    if (std.mem.indexOf(u8, name, ".gdn.") != null and !std.mem.endsWith(u8, name, ".gdn.norm")) return true;
    if (std.mem.endsWith(u8, name, ".qsa.q.hi2v5blob") or std.mem.endsWith(u8, name, ".qsa.o.hi2v5blob")) return true;
    if (shard_qsa_kv and (std.mem.endsWith(u8, name, ".qsa.k.hi2v5blob") or std.mem.endsWith(u8, name, ".qsa.v.hi2v5blob"))) return true;
    if (std.mem.endsWith(u8, name, ".moe.w13.hi2v5blob") or
        std.mem.endsWith(u8, name, ".moe.w2.hi2v5blob") or
        std.mem.endsWith(u8, name, ".moe.sh_gate.hi2v5blob") or
        std.mem.endsWith(u8, name, ".moe.sh_up.hi2v5blob") or
        std.mem.endsWith(u8, name, ".moe.sh_down.hi2v5blob"))
    {
        return true;
    }
    return false;
}

fn computeWeightVramBytesTp(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
) usize {
    const w: usize = @max(@as(usize, 1), @as(usize, tp_world));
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
            const raw_len: usize = @intCast(ent.byte_len);
            const eff_len: usize = if (w > 1 and isEntryShardedForTp(ent.name, shard_qsa_kv))
                (raw_len + w - 1) / w + 65536
            else
                raw_len;
            vram_bytes += std.mem.alignForward(usize, @max(eff_len, 64), 128) + 256;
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
    return computePerSlotStateBytesTp(mc, num_ple, num_gdn, num_qsa, max_seq, kv_mode, 1);
}

fn computePerSlotStateBytesTp(
    mc: *const model_config.ModelConfig,
    num_ple: usize,
    num_gdn: usize,
    num_qsa: usize,
    max_seq: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) usize {
    const sh = Qwen4ShardingPlan.init(mc, tp_world, 0) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_k: usize = @intCast(sh.d_k);
    const d_v: usize = @intCast(sh.d_v);
    const h_kv: usize = @intCast(sh.h_kv_local);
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
    return computeScratchSizesTp(mc, max_seq, max_m, 1, 1);
}

fn computeScratchSizesEx(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize, max_active_seqs: usize) [57]usize {
    return computeScratchSizesTp(mc, max_seq, max_m, max_active_seqs, 1);
}

fn computeScratchSizesTp(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
) [59]usize {
    const sh = Qwen4ShardingPlan.init(mc, tp_world, 0) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const max_s: usize = @max(max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, max_s * 4), 4);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const h_v: usize = @intCast(sh.h_v_local);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const vdim: usize = @intCast(sh.v_dim_local);
    const h_q: usize = @intCast(sh.h_q_local);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const top_k: usize = @intCast(mc.num_experts_per_tok);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(sh.inter_local);
    const sh_inter: usize = @intCast(sh.sh_inter_local);
    const vocab_local: usize = @intCast(sh.vocab_local);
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
        max_s * vocab_local * 4,
        @max(max_s * 4, 64),
        max_s * 64 * 4, // argmax_part_val
        max_s * 64 * 4, // argmax_part_idx
        max_s * 4, // argmax_tp_val
        max_s * 4, // argmax_tp_idx
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        @max(top_k, 8) * 4,
        @max(top_k, 8) * 4,
    };
}

fn computeScratchVramBytes(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize) usize {
    return computeScratchVramBytesTp(mc, max_seq, max_m, 1, 1);
}

fn computeScratchVramBytesEx(mc: *const model_config.ModelConfig, max_seq: usize, max_m: usize, max_active_seqs: usize) usize {
    return computeScratchVramBytesTp(mc, max_seq, max_m, max_active_seqs, 1);
}

fn computeScratchVramBytesTp(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
) usize {
    const scratch_sizes = computeScratchSizesTp(mc, max_seq, max_m, max_active_seqs, tp_world);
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
    return estimateServingVramFromPackTp(allocator, pack_path, max_seq, max_chunk, 0, .fp16, 1);
}

pub fn estimateServingVramFromPackEx(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
) !Qwen4VramEstimate {
    return estimateServingVramFromPackTp(allocator, pack_path, max_seq, max_chunk, moe_offload_vram_mb, kv_mode, 1);
}

pub fn estimateServingVramFromPackTp(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !Qwen4VramEstimate {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    try pack_qwen4.validateQwen4KernelInvariants(&mc);

    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try Qwen4ShardingPlan.init(&mc, w, 0);

    var num_ple: usize = 0;
    var num_gdn: usize = 0;
    var num_qsa: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) num_ple += 1;
        if (mc.isFullAttnLayer(@intCast(l))) num_qsa += 1 else num_gdn += 1;
    }
    const offload_moe = (moe_offload_vram_mb > 0);
    const w_bytes = computeWeightVramBytesTp(stream.entries, mc.n_routed_experts, offload_moe, w, sh.shard_qsa_kv) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    const s_bytes = computePerSlotStateBytesTp(&mc, num_ple, num_gdn, num_qsa, @intCast(max_seq), kv_mode, w);
    const est_scratch = computeScratchVramBytesTp(&mc, @intCast(max_seq), @intCast(max_chunk), 1, w);
    return .{
        .weights_bytes = w_bytes,
        .per_slot_bytes = s_bytes,
        .scratch_bytes = est_scratch,
    };
}

pub const Qwen4Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32 = 0,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    sh: Qwen4ShardingPlan,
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

    fn uploadEntryByteRange(self: *Qwen4Weights, name: []const u8, byte_off: usize, byte_len: usize) !arena_mod.VramSlice {
        const bytes = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(bytes);
        if (byte_off + byte_len > bytes.len) return error.ShapeMismatch;
        return try self.weights_arena.allocUpload(self.device, bytes[byte_off..][0..byte_len], 128);
    }

    fn uploadGdnConv1dShard(self: *Qwen4Weights, name: []const u8, kernel_size: u32) !arena_mod.VramSlice {
        if (self.tp_world == 1) return self.uploadEntry(name);
        const bytes = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(bytes);
        const row_bytes: usize = @as(usize, kernel_size) * 2;
        const sh = self.sh;
        const total_rows: usize = sh.c_gdn_local;
        const dst = try self.allocator.alloc(u8, total_rows * row_bytes);
        defer self.allocator.free(dst);

        const q_off = @as(usize, sh.gdn_q_row_off) * row_bytes;
        const k_off = @as(usize, sh.gdn_k_row_off) * row_bytes;
        const v_off = @as(usize, sh.gdn_v_row_off) * row_bytes;
        const q_len = @as(usize, sh.k_dim_local) * row_bytes;
        const v_len = @as(usize, sh.v_dim_local) * row_bytes;
        if (q_off + q_len > bytes.len or k_off + q_len > bytes.len or v_off + v_len > bytes.len) {
            return error.ShapeMismatch;
        }
        @memcpy(dst[0..q_len], bytes[q_off..][0..q_len]);
        @memcpy(dst[q_len..][0..q_len], bytes[k_off..][0..q_len]);
        @memcpy(dst[2 * q_len ..][0..v_len], bytes[v_off..][0..v_len]);
        return try self.weights_arena.allocUpload(self.device, dst, 128);
    }

    fn uploadV5BlobBytes(self: *Qwen4Weights, blob_bytes: []const u8) !V5WeightHandle {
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

    fn uploadV5Blob(self: *Qwen4Weights, name: []const u8) !V5WeightHandle {
        const blob_bytes = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(blob_bytes);
        return self.uploadV5BlobBytes(blob_bytes);
    }

    fn uploadV5BlobRowShard(self: *Qwen4Weights, name: []const u8, block_lo: u32, block_hi: u32, r_slice: u32) !V5WeightHandle {
        if (self.tp_world == 1) return self.uploadV5Blob(name);
        const raw = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(raw);
        const sliced = try hi2_v5.sliceRowShardedV5Blob(self.allocator, raw, block_lo, block_hi, r_slice);
        defer self.allocator.free(sliced);
        return self.uploadV5BlobBytes(sliced);
    }

    fn uploadV5BlobRowRanges(self: *Qwen4Weights, name: []const u8, ranges: []const hi2_v5.RowBlockRange) !V5WeightHandle {
        if (self.tp_world == 1) return self.uploadV5Blob(name);
        const raw = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(raw);
        const sliced = try hi2_v5.sliceRowRangesV5Blob(self.allocator, raw, ranges);
        defer self.allocator.free(sliced);
        return self.uploadV5BlobBytes(sliced);
    }

    fn uploadV5BlobKShard(self: *Qwen4Weights, name: []const u8, k_lo: u32, k_slice: u32) !V5WeightHandle {
        if (self.tp_world == 1) return self.uploadV5Blob(name);
        const raw = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(raw);
        const sliced = try hi2_v5.sliceKShardedV5Blob(self.allocator, raw, k_lo, k_slice);
        defer self.allocator.free(sliced);
        return self.uploadV5BlobBytes(sliced);
    }

    fn uploadV5BlobSplitHalfRowShard(self: *Qwen4Weights, name: []const u8, half_rows: u32, part_off: u32, part_len: u32) !V5WeightHandle {
        if (self.tp_world == 1) return self.uploadV5Blob(name);
        const raw = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        defer self.allocator.free(raw);
        const sliced = try hi2_v5.sliceSplitHalfRowShardedV5Blob(
            self.allocator,
            raw,
            half_rows,
            part_off / hi2_v5.ROW_GROUP,
            (part_off + part_len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
            part_len,
        );
        defer self.allocator.free(sliced);
        return self.uploadV5BlobBytes(sliced);
    }

    fn uploadV5DescsOnly(self: *Qwen4Weights, name: []const u8, shard_kind: enum { none, w13, w2 }) !struct { handle: V5WeightHandle, blob_bytes: []align(64) u8 } {
        const raw = try self.stream.?.readEntryAllocDropCache(self.allocator, name);
        const blob_bytes: []align(64) u8 = if (self.tp_world == 1 or shard_kind == .none) raw else blk: {
            defer self.allocator.free(raw);
            const sliced = switch (shard_kind) {
                .none => unreachable,
                .w13 => try hi2_v5.sliceSplitHalfRowShardedV5Blob(
                    self.allocator,
                    raw,
                    self.mc.intermediate_size,
                    self.sh.moe_w13_part_off / hi2_v5.ROW_GROUP,
                    (self.sh.moe_w13_part_off + self.sh.inter_local + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
                    self.sh.inter_local,
                ),
                .w2 => try hi2_v5.sliceKShardedV5Blob(self.allocator, raw, self.sh.moe_w2_k_lo, self.sh.inter_local),
            };
            defer self.allocator.free(sliced);
            const aligned = try self.allocator.alignedAlloc(u8, .@"64", sliced.len);
            @memcpy(aligned, sliced);
            break :blk aligned;
        };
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
        return initFromPackSharded(allocator, device, 0, mem_kind, pack_path, cfg, 1, 0);
    }

    pub fn initFromPackSharded(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: Qwen4EngineConfig,
        tp_world: u32,
        tp_rank: u32,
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

        const sh = try Qwen4ShardingPlan.init(&mc, tp_world, tp_rank);

        var ple_total_bytes: u64 = 0;
        for (stream.entries) |ent| {
            if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) {
                ple_total_bytes += ent.byte_len;
            }
        }
        const ple_mode = ngram.resolvePleStorageMode(cfg.ple_storage, ple_total_bytes);

        const offload_moe = cfg.moeOffloadEnabled();
        const vram_bytes = computeWeightVramBytesTp(stream.entries, mc.n_routed_experts, offload_moe, tp_world, sh.shard_qsa_kv);

        var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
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
            .dev_idx = dev_idx,
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .sh = sh,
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
        self.lm_head = try self.uploadV5BlobRowShard("lm_head.hi2v5blob", sh.lm_block_lo, sh.lm_block_hi, sh.vocab_local);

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
        const H: usize = @intCast(mc.hidden_size);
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
                if (tp_rank > 0) {
                    // Rank 0 drives PLE gather on CPU and copies `ple_e` to all ranks.
                    backing = .{ .ram = .{
                        .views = try allocator.alloc(ngram.ShardInt8View, 0),
                        .i8_allocs = try allocator.alloc([]align(64) u8, 0),
                        .scale_allocs = try allocator.alloc([]align(64) u8, 0),
                    } };
                } else if (ple_mode == .ram) {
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
                const qkv_ranges = [_]hi2_v5.RowBlockRange{
                    .{
                        .block_lo = sh.gdn_q_row_off / hi2_v5.ROW_GROUP,
                        .block_hi = (sh.gdn_q_row_off + sh.k_dim_local) / hi2_v5.ROW_GROUP,
                        .r_slice = sh.k_dim_local,
                    },
                    .{
                        .block_lo = sh.gdn_k_row_off / hi2_v5.ROW_GROUP,
                        .block_hi = (sh.gdn_k_row_off + sh.k_dim_local) / hi2_v5.ROW_GROUP,
                        .r_slice = sh.k_dim_local,
                    },
                    .{
                        .block_lo = sh.gdn_v_row_off / hi2_v5.ROW_GROUP,
                        .block_hi = (sh.gdn_v_row_off + sh.v_dim_local) / hi2_v5.ROW_GROUP,
                        .r_slice = sh.v_dim_local,
                    },
                };
                const hv_off: usize = sh.gdn_hv_lo;
                const hv_loc: usize = sh.h_v_local;
                lw.attn = .{ .gdn = .{
                    .qkv = try self.uploadV5BlobRowRanges(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.hi2v5blob", .{l}), &qkv_ranges),
                    .z = try self.uploadV5BlobRowShard(
                        try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.hi2v5blob", .{l}),
                        sh.gdn_z_row_off / hi2_v5.ROW_GROUP,
                        (sh.gdn_z_row_off + sh.v_dim_local) / hi2_v5.ROW_GROUP,
                        sh.v_dim_local,
                    ),
                    .out = try self.uploadV5BlobKShard(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.hi2v5blob", .{l}), sh.gdn_out_k_lo, sh.v_dim_local),
                    .in_proj_a = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), hv_off * H * 2, hv_loc * H * 2),
                    .in_proj_b = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), hv_off * H * 2, hv_loc * H * 2),
                    .conv1d = try self.uploadGdnConv1dShard(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), mc.linear_conv_kernel_dim),
                    .a_log = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), hv_off * 4, hv_loc * 4),
                    .dt_bias = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), hv_off * 2, hv_loc * 2),
                    .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l})),
                } };
                lw.sub_idx = self.num_gdn_layers;
                self.num_gdn_layers += 1;
            } else {
                const q_name = try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.hi2v5blob", .{l});
                const q_vh = try self.uploadV5BlobRowShard(
                    q_name,
                    sh.qsa_q_row_off / hi2_v5.ROW_GROUP,
                    (sh.qsa_q_row_off + sh.qsa_q_rows_local) / hi2_v5.ROW_GROUP,
                    sh.qsa_q_rows_local,
                );
                const k_vh = if (sh.shard_qsa_kv)
                    try self.uploadV5BlobRowShard(
                        try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v5blob", .{l}),
                        sh.qsa_kv_row_off / hi2_v5.ROW_GROUP,
                        (sh.qsa_kv_row_off + sh.qsa_kv_rows_local) / hi2_v5.ROW_GROUP,
                        sh.qsa_kv_rows_local,
                    )
                else
                    try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.hi2v5blob", .{l}));
                const v_vh = if (sh.shard_qsa_kv)
                    try self.uploadV5BlobRowShard(
                        try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v5blob", .{l}),
                        sh.qsa_kv_row_off / hi2_v5.ROW_GROUP,
                        (sh.qsa_kv_row_off + sh.qsa_kv_rows_local) / hi2_v5.ROW_GROUP,
                        sh.qsa_kv_rows_local,
                    )
                else
                    try self.uploadV5Blob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.hi2v5blob", .{l}));

                lw.attn = .{ .qsa = .{
                    .q = q_vh,
                    .k = k_vh,
                    .v = v_vh,
                    .o = try self.uploadV5BlobKShard(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.hi2v5blob", .{l}), sh.qsa_o_k_lo, sh.qsa_o_k_slice),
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
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l}), .w13);
                moe_w13_blobs.?[l] = r.blob_bytes;
                break :blk r.handle;
            } else try self.uploadV5BlobSplitHalfRowShard(
                try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.hi2v5blob", .{l}),
                mc.intermediate_size,
                sh.moe_w13_part_off,
                sh.inter_local,
            );

            const w2_res = if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l}), .w2);
                moe_w2_blobs.?[l] = r.blob_bytes;
                break :blk r.handle;
            } else try self.uploadV5BlobKShard(
                try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.hi2v5blob", .{l}),
                sh.moe_w2_k_lo,
                sh.inter_local,
            );

            lw.moe = .{
                .gate = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l})),
                .sh_gate_w = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l})),
                .w13 = w13_res,
                .w2 = w2_res,
                .sh_gate = try self.uploadV5BlobRowShard(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.hi2v5blob", .{l}),
                    sh.moe_sh_off / hi2_v5.ROW_GROUP,
                    (sh.moe_sh_off + sh.sh_inter_local) / hi2_v5.ROW_GROUP,
                    sh.sh_inter_local,
                ),
                .sh_up = try self.uploadV5BlobRowShard(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.hi2v5blob", .{l}),
                    sh.moe_sh_off / hi2_v5.ROW_GROUP,
                    (sh.moe_sh_off + sh.sh_inter_local) / hi2_v5.ROW_GROUP,
                    sh.sh_inter_local,
                ),
                .sh_down = try self.uploadV5BlobKShard(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.hi2v5blob", .{l}),
                    sh.moe_sh_off,
                    sh.sh_inter_local,
                ),
            };

            self.layers[l] = lw;
            loaded_layers = l + 1;
        }

        if (offload_moe) {
            const qc = try device.createQueue(dev_idx, .normal);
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
                    .dev_idx = dev_idx,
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

        if (self.ple_storage == .ram or self.num_ple_layers == 0 or tp_rank > 0) {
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

    fn saveFromArenaSlot(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        state_arena: *const arena_mod.VramArena,
        sl: *const Qwen4SeqSlot,
        prefix_tokens: usize,
    ) !Qwen4PrefixSnapshot {
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const i_d: usize = @intCast(mc.indexer_head_dim);
        const comp_bytes = (prefix_tokens / i_comp) * i_d * 2;
        const ple = try allocAndCopyArr(allocator, device, state_arena, sl.ple_conv_state, null);
        errdefer freeArr(allocator, ple);
        const gdc = try allocAndCopyArr(allocator, device, state_arena, sl.gdn_conv_state, null);
        errdefer freeArr(allocator, gdc);
        const gdr = try allocAndCopyArr(allocator, device, state_arena, sl.gdn_rec_state, null);
        errdefer freeArr(allocator, gdr);
        const qr = try allocAndCopyArr(allocator, device, state_arena, sl.qsa_idx_k_ring, null);
        errdefer freeArr(allocator, qr);
        const qc = try allocAndCopyArr(allocator, device, state_arena, sl.qsa_idx_k_comp, comp_bytes);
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

    fn saveFromSlot(eng: *const Qwen4Engine, sl: *const Qwen4SeqSlot, prefix_tokens: usize) !Qwen4PrefixSnapshot {
        return saveFromArenaSlot(eng.allocator, eng.device, &eng.w.mc, &eng.state_arena, sl, prefix_tokens);
    }

    fn restoreToArenaSlot(
        self: *const Qwen4PrefixSnapshot,
        device: hal.DeviceHAL,
        state_arena: *const arena_mod.VramArena,
        sl: *const Qwen4SeqSlot,
    ) !void {
        for (self.ple_states, 0..) |b, i| try state_arena.copyIn(device, sl.ple_conv_state[i], b);
        for (self.gdn_cstates, 0..) |b, i| try state_arena.copyIn(device, sl.gdn_conv_state[i], b);
        for (self.gdn_rstates, 0..) |b, i| try state_arena.copyIn(device, sl.gdn_rec_state[i], b);
        for (self.qsa_rings, 0..) |b, i| try state_arena.copyIn(device, sl.qsa_idx_k_ring[i], b);
        for (self.qsa_comps, 0..) |b, i| {
            if (b.len > 0) {
                const dst = sl.qsa_idx_k_comp[i];
                try state_arena.copyIn(device, .{ .va = dst.va, .offset = dst.offset, .size = b.len }, b);
            }
        }
    }

    fn restoreToSlot(self: *const Qwen4PrefixSnapshot, eng: *const Qwen4Engine, sl: *const Qwen4SeqSlot) !void {
        return self.restoreToArenaSlot(eng.device, &eng.state_arena, sl);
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
    peer_swapped_kv: []KvOffloadMod.SwappedSeq = &.{},
    peer_snaps: []Qwen4PrefixSnapshot = &.{},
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
    argmax_tp_val: arena_mod.VramSlice,
    argmax_tp_idx: arena_mod.VramSlice,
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
    ple_stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(.{ 0, 0 }),
    ple_ready_sigs: []hal.Signal,
    tp_world: u32 = 1,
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

    fn pleSig(self: *const PleWorker, rank: usize, ple_idx: usize) hal.Signal {
        return self.ple_ready_sigs[ple_idx * @max(@as(usize, 1), self.tp_world) + rank];
    }

    fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        w: *const Qwen4Weights,
        disk_reader: ?*ngram.DiskPleReader,
        host_ngram_rids: []u64,
        max_active_seqs: usize,
        stage_bytes: usize,
        tp_world: u32,
        enable_async: bool,
    ) !*PleWorker {
        const pw = try allocator.create(PleWorker);
        errdefer allocator.destroy(pw);

        const max_s = @max(max_active_seqs, 1);
        const job_items = try allocator.alloc(PleSeqSlice, max_s);
        errdefer allocator.free(job_items);

        const num_ple = w.num_ple_layers;
        const w_cnt: usize = @max(@as(usize, 1), tp_world);
        var stage0: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage1: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(.{ 0, 0 });
        var sigs: []hal.Signal = &.{};
        var use_async = false;

        if (enable_async and num_ple > 0 and w_cnt <= abi.HIX2_TP_MAX_WORLD) {
            const total_sigs = num_ple * w_cnt;
            sigs = try allocator.alloc(hal.Signal, total_sigs);
            errdefer allocator.free(sigs);
            var sigs_inited: usize = 0;
            errdefer {
                for (0..sigs_inited) |idx| {
                    device.freeSignal(@intCast(idx % w_cnt), sigs[idx]);
                }
            }
            for (0..total_sigs) |idx| {
                sigs[idx] = try device.allocSignal(@intCast(idx % w_cnt));
                sigs_inited += 1;
            }
            var all_sigs_ok = true;
            for (sigs) |s| {
                if (s.host_ptr == null or s.handle_va == 0) {
                    all_sigs_ok = false;
                    break;
                }
            }
            if (all_sigs_ok) {
                stage0 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage0);
                stage1 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage1);
                if (stage0.host_ptr != null and stage1.host_ptr != null) {
                    stage_vas[0] = .{ stage0.va, stage1.va };
                    var peer_ok = true;
                    for (1..w_cnt) |r| {
                        stage_vas[r][0] = device.enablePeerAccess(0, @intCast(r), stage0) catch {
                            peer_ok = false;
                            break;
                        };
                        stage_vas[r][1] = device.enablePeerAccess(0, @intCast(r), stage1) catch {
                            peer_ok = false;
                            break;
                        };
                    }
                    if (peer_ok) {
                        use_async = true;
                    } else {
                        device.freeMem(stage1);
                        device.freeMem(stage0);
                        stage0.size = 0;
                        stage1.size = 0;
                    }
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
            .ple_stage_vas = stage_vas,
            .ple_ready_sigs = sigs,
            .tp_world = @intCast(w_cnt),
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
            const w_cnt: usize = @max(@as(usize, 1), self.tp_world);
            for (self.ple_ready_sigs, 0..) |s, idx| device.freeSignal(@intCast(idx % w_cnt), s);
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
            const w_cnt: usize = @max(@as(usize, 1), self.tp_world);
            const sig_base = lw.ple_idx * w_cnt;
            const sig_end = sig_base + w_cnt;
            for (self.ple_ready_sigs[sig_base..sig_end]) |sig| {
                const sig_ptr: *i64 = @ptrCast(@volatileCast(sig.host_ptr.?));
                @atomicStore(i64, sig_ptr, 0, .release);
            }
            released = sig_end;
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

    fn allocSlot(self: *Qwen4GraphCache, allocator: std.mem.Allocator, device: hal.DeviceHAL, dev_idx: u32, key: Qwen4GraphKey) !*Qwen4GraphEntry {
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
        dst.graph = try hal.AqlGraph.init(allocator, device, dev_idx, GRAPH_KA_CAPACITY);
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
    sel_blocks_pin: hal.GpuBuf,
    sel_counts_pin: hal.GpuBuf,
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
        max_m: usize,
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
        const sel_blocks_pin = try device.allocMem(0, @max(max_m, 1) * sel_cap * 4, .host_pinned);
        errdefer device.freeMem(sel_blocks_pin);
        const sel_counts_pin = try device.allocMem(0, @max(max_m, 1) * 4, .host_pinned);
        errdefer device.freeMem(sel_counts_pin);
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
            .sel_blocks_pin = sel_blocks_pin,
            .sel_counts_pin = sel_counts_pin,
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
        device.freeMem(self.sel_counts_pin);
        device.freeMem(self.sel_blocks_pin);
        device.freeMem(self.miss_count);
        device.freeMem(self.d2h_descs);
        device.freeMem(self.h2d_descs);
        device.freeMem(self.planned_slots);
        device.freeMem(self.free_slots);
        self.pool.deinit();
    }
};

pub const Qwen4PeerRank = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: hal.Signal,
    drain_sig: hal.Signal,
    k: Qwen4Kernels,
    w: Qwen4Weights,
    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager = null,
    radix: ?RadixMod.RadixTree = null,
    kv_q_copy: ?hal.QueueHandle = null,
    owns_kv_q_copy: bool = false,
    kv_offload: ?KvOffloadMod.KvOffloadStore = null,
    snaps: []Qwen4PrefixSnapshot,
    scratch: Qwen4Scratch,
    slots: []Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
    graph_cache: Qwen4GraphCache = .{},
};

const Qwen4RankView = struct {
    rank: usize,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: *hal.Signal,
    k: *const Qwen4Kernels,
    w: *Qwen4Weights,
    state_arena: *arena_mod.VramArena,
    scratch_arena: *arena_mod.VramArena,
    kv_pager: *?KvPagerMod.KvPager,
    radix: *?RadixMod.RadixTree,
    kv_offload: *?KvOffloadMod.KvOffloadStore,
    scratch: *const Qwen4Scratch,
    slots: []Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
};

const RankResources = struct {
    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager,
    radix: ?RadixMod.RadixTree,
    kv_q_copy: ?hal.QueueHandle,
    owns_kv_q_copy: bool,
    kv_offload: ?KvOffloadMod.KvOffloadStore,
    scratch: Qwen4Scratch,
    slots: []Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
    zero_descs_per_slot: usize,
    max_split_toks: u32,

    fn deinitAll(self: *RankResources, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        if (self.radix) |*rt| rt.deinit();
        for (self.slots) |*sl| {
            sl.history.deinit(allocator);
            allocator.free(sl.ple_conv_state);
            allocator.free(sl.gdn_conv_state);
            allocator.free(sl.gdn_rec_state);
            allocator.free(sl.qsa_idx_k_ring);
            allocator.free(sl.qsa_idx_k_comp);
        }
        allocator.free(self.slots);
        if (self.kv_offload) |*kvo| kvo.deinit();
        if (self.owns_kv_q_copy) {
            if (self.kv_q_copy) |kc| device.destroyQueue(kc);
        }
        if (self.kv_pager) |*kp| kp.deinit();
        device.freeMem(self.zero_descs_buf);
        self.scratch_arena.deinit(device);
        self.state_arena.deinit(device);
    }
};

fn initRankResources(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    weights: *const Qwen4Weights,
    cfg: Qwen4EngineConfig,
    tp_world: u32,
    use_qsa_ws: bool,
) !RankResources {
    const mc = &weights.mc;
    const sh = weights.sh;
    const max_m: usize = @intCast(cfg.max_chunk);
    const max_seq: usize = @intCast(cfg.max_seq_len);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const d_k: usize = @intCast(sh.d_k);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_v: usize = @intCast(sh.d_v);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const vdim: usize = @intCast(sh.v_dim_local);
    const h_q: usize = @intCast(sh.h_q_local);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const top_k: usize = @intCast(mc.num_experts_per_tok);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(sh.inter_local);
    const sh_inter: usize = @intCast(sh.sh_inter_local);
    const vocab_local: usize = @intCast(sh.vocab_local);
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) - 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) - 1);
    const blk_sz: usize = 16;
    const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
    const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;
    const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
    const max_pairs: usize = max_m * top_k;
    const max_ctas: usize = (max_pairs + 31) / 32 + n_exp;

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const qsa_ring_sz = i_comp * i_d * 2;
    const qsa_comp_sz = num_comp_blocks * i_d * 2;

    const zero_descs_per_slot: usize = weights.num_ple_layers + 2 * weights.num_gdn_layers + weights.num_qsa_layers;
    const zero_descs_buf = try device.allocMem(
        dev_idx,
        @max(@as(usize, 1), cfg.max_active_seqs * zero_descs_per_slot) * @sizeOf(abi.Hix2BatchCopyDesc),
        .host_pinned,
    );
    errdefer device.freeMem(zero_descs_buf);

    const non_kv_per_slot =
        weights.num_ple_layers * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
        weights.num_gdn_layers * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
        weights.num_qsa_layers * (std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + 512);
    const kv_blocks: usize = if (cfg.kv_blocks_per_layer > 0) cfg.kv_blocks_per_layer else cfg.max_active_seqs * num_blocks;
    const qsa_specs = try allocator.alloc(KvPagerMod.KvLayerSpec, weights.num_qsa_layers);
    defer allocator.free(qsa_specs);
    @memset(qsa_specs, KvPagerMod.KvLayerSpec{ .window = 0 });
    const kv_arena_bytes = if (weights.num_qsa_layers > 0 and !use_qsa_ws)
        KvPagerMod.KvPager.requiredArenaBytes(cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D)
    else
        0;
    const state_bytes = cfg.max_active_seqs * non_kv_per_slot + kv_arena_bytes + 16384;

    var state_arena = try arena_mod.VramArena.init(device, dev_idx, state_bytes, mem_kind);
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
                kv_q_copy = try device.createQueue(dev_idx, .normal);
                owns_kv_q_copy = true;
            }
            const slot_bytes = std.mem.alignForward(usize, weights.num_qsa_layers * kp.block_bytes, 4096);
            const n_ram = if (cfg.kv_offload_ram_slots > 0)
                cfg.kv_offload_ram_slots
            else
                @max(@as(usize, 4), (cfg.kv_offload_ram_mb * 1024 * 1024) / @max(@as(usize, 1), slot_bytes));
            kv_offload_opt = try KvOffloadMod.KvOffloadStore.init(allocator, device, kv_q_copy, .{
                .dev_idx = dev_idx,
                .block_bytes = kp.block_bytes,
                .num_tracked_layers = weights.num_qsa_layers,
                .num_ram_slots = n_ram,
                .disk_path = cfg.kv_offload_disk_path,
            });
        }
    }
    errdefer if (kv_offload_opt) |*kvo| kvo.deinit();

    const max_s: usize = @max(cfg.max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, max_s * 4), 4);
    const num_ple_slices: usize = @max(@as(usize, 1), weights.num_ple_layers);
    const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
    const qsa_score_stride = max_seq / i_comp + 1;
    const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
    const scratch_bytes = computeScratchVramBytesTp(mc, max_seq, max_m, cfg.max_active_seqs, tp_world);

    var scratch_arena = try arena_mod.VramArena.init(device, dev_idx, scratch_bytes, mem_kind);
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
        .logits = try scratch_arena.alloc(max_s * vocab_local * 4, 256),
        .out_tok = try scratch_arena.alloc(@max(max_s * 4, 64), 256),
        .argmax_part_val = try scratch_arena.alloc(max_s * 64 * 4, 256),
        .argmax_part_idx = try scratch_arena.alloc(max_s * 64 * 4, 256),
        .argmax_tp_val = try scratch_arena.alloc(max_s * 4, 256),
        .argmax_tp_idx = try scratch_arena.alloc(max_s * 4, 256),
        .v5_splitk_partial = try scratch_arena.alloc(hi2_v5.V5_SPLITK_MAX_ELEMS * 4, 256),
        .pred_rids = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
        .pred_rwts = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
    };

    return .{
        .state_arena = state_arena,
        .scratch_arena = scratch_arena,
        .kv_pager = kv_pager_opt,
        .radix = radix_opt,
        .kv_q_copy = kv_q_copy,
        .owns_kv_q_copy = owns_kv_q_copy,
        .kv_offload = kv_offload_opt,
        .scratch = scratch,
        .slots = slots,
        .zero_descs_buf = zero_descs_buf,
        .zero_descs_per_slot = zero_descs_per_slot,
        .max_split_toks = @intCast(max_split_toks),
    };
}

pub const Qwen4Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: hal.Signal,
    cfg: Qwen4EngineConfig,
    k: Qwen4Kernels,
    w: Qwen4Weights,
    tp_world: u32 = 1,
    tp_group: ?p2p_tp.TpGroup = null,
    owns_tp_group: bool = false,
    peer_ranks: []Qwen4PeerRank = &.{},
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    host_tp_logits: []f32 = &.{},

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

    fn rankGraphCache(self: *Qwen4Engine, r: usize) *Qwen4GraphCache {
        return if (r == 0) &self.graph_cache else &self.peer_ranks[r - 1].graph_cache;
    }

    fn rankAt(self: *Qwen4Engine, r: usize) Qwen4RankView {
        if (r == 0) {
            return .{
                .rank = 0,
                .dev_idx = 0,
                .q = self.q,
                .sig = self.sig,
                .drain_sig = &self.drain_sig,
                .k = &self.k,
                .w = &self.w,
                .state_arena = &self.state_arena,
                .scratch_arena = &self.scratch_arena,
                .kv_pager = &self.kv_pager,
                .radix = &self.radix,
                .kv_offload = &self.kv_offload,
                .scratch = &self.scratch,
                .slots = self.slots,
                .zero_descs_buf = self.zero_descs_buf,
            };
        }
        const pr = &self.peer_ranks[r - 1];
        return .{
            .rank = r,
            .dev_idx = pr.dev_idx,
            .q = pr.q,
            .sig = &pr.sig,
            .drain_sig = &pr.drain_sig,
            .k = &pr.k,
            .w = &pr.w,
            .state_arena = &pr.state_arena,
            .scratch_arena = &pr.scratch_arena,
            .kv_pager = &pr.kv_pager,
            .radix = &pr.radix,
            .kv_offload = &pr.kv_offload,
            .scratch = &pr.scratch,
            .slots = pr.slots,
            .zero_descs_buf = pr.zero_descs_buf,
        };
    }

    pub fn copyOutFullLogits(self: *const Qwen4Engine, dst_full: []f32, sample_row: usize) !void {
        const vocab_size: usize = @intCast(self.w.mc.vocab_size);
        if (dst_full.len < vocab_size) return error.LengthMismatch;
        if (self.tp_world == 1) {
            const v_loc = self.w.sh.vocab_local;
            const src_slice = arena_mod.VramSlice{
                .va = self.scratch.logits.va + sample_row * v_loc * 4,
                .offset = self.scratch.logits.offset + sample_row * v_loc * 4,
                .size = v_loc * 4,
            };
            try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(dst_full[0..v_loc]), src_slice);
            return;
        }
        for (0..self.tp_world) |r| {
            const sc: *const Qwen4Scratch = if (r == 0) &self.scratch else &self.peer_ranks[r - 1].scratch;
            const sa: *const arena_mod.VramArena = if (r == 0) &self.scratch_arena else &self.peer_ranks[r - 1].scratch_arena;
            const w_r: *const Qwen4Weights = if (r == 0) &self.w else &self.peer_ranks[r - 1].w;
            const v_start: usize = w_r.sh.vocab_start;
            const v_loc: usize = w_r.sh.vocab_local;
            const src_slice = arena_mod.VramSlice{
                .va = sc.logits.va + sample_row * v_loc * 4,
                .offset = sc.logits.offset + sample_row * v_loc * 4,
                .size = v_loc * 4,
            };
            try sa.copyOut(self.device, std.mem.sliceAsBytes(dst_full[v_start .. v_start + v_loc]), src_slice);
        }
    }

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
        return initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, cfg, 1, null, &.{0}, null);
    }

    pub fn initFromPackTp(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: Qwen4EngineConfig,
        tp_world: u32,
        topo_opt: ?hal.TopologyInfo,
        gpu_ids: []const u32,
        ext_tp_group: ?p2p_tp.TpGroup,
    ) !*Qwen4Engine {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_world > 1 and gpu_ids.len < tp_world) return error.InvalidGpu;

        const eng = try allocator.create(Qwen4Engine);
        errdefer allocator.destroy(eng);

        const kernels = try loadQwen4KernelsForDev(allocator, io, device, hsaco_dir, 0);
        const drain_sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, drain_sig);
        var weights = try Qwen4Weights.initFromPackSharded(allocator, device, 0, mem_kind, pack_path, cfg, tp_world, 0);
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
        const H: usize = @intCast(mc.hidden_size);
        const top_k: usize = @intCast(mc.num_experts_per_tok);
        const max_pairs: usize = max_m * top_k;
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
        const host_tp_logits: []f32 = if (tp_world > 1) try allocator.alloc(f32, mc.vocab_size) else &.{};
        errdefer if (host_tp_logits.len > 0) allocator.free(host_tp_logits);

        const ple_worker = try PleWorker.init(
            allocator,
            io,
            device,
            &weights,
            null,
            host_ngram_rids,
            cfg.max_active_seqs,
            ple_stage_bytes,
            tp_world,
            true,
        );
        errdefer ple_worker.freeGpuAndDestroy(device, true);

        const use_qsa_ws = (tp_world == 1 and weights.num_qsa_layers > 0 and cfg.qsa_ws_vram_slots > 0);
        const snap_n = @max(@as(usize, 1), cfg.max_snapshots);
        const snaps = try allocator.alloc(Qwen4SnapSlot, snap_n);
        errdefer allocator.free(snaps);
        @memset(snaps, Qwen4SnapSlot{});

        var r0 = try initRankResources(allocator, device, 0, mem_kind, &weights, cfg, tp_world, use_qsa_ws);
        errdefer r0.deinitAll(allocator, device);

        var qsa_ws_opt: ?QsaWsRuntime = if (use_qsa_ws) blk: {
            const max_seq: usize = @intCast(cfg.max_seq_len);
            const blk_sz: usize = 16;
            const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
            const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
            const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
            const h_kv: usize = @intCast(weights.sh.h_kv_local);
            const D: usize = @intCast(mc.head_dim);
            break :blk try QsaWsRuntime.init(
                allocator,
                device,
                mem_kind,
                weights.num_qsa_layers,
                cfg,
                num_blocks,
                max_m,
                max_sel,
                KvPagerMod.bytesPerBlock(cfg.kv_mode, h_kv, D, blk_sz),
            );
        } else null;
        errdefer if (qsa_ws_opt) |*ws| ws.deinit(allocator, device);

        var tp_group_opt: ?p2p_tp.TpGroup = ext_tp_group;
        var owns_tp_group = false;
        if (tp_world > 1 and tp_group_opt == null) {
            const topo = topo_opt orelse return error.InvalidGpu;
            const ar_max_bytes = @max(@as(usize, 4096), max_m * H * 2);
            tp_group_opt = try p2p_tp.TpGroup.init(
                allocator,
                io,
                device,
                hsaco_dir,
                topo,
                mem_kind,
                gpu_ids[0..tp_world],
                ar_max_bytes,
            );
            owns_tp_group = true;
        }
        errdefer if (owns_tp_group) {
            if (tp_group_opt) |*tg| tg.deinit();
        };

        var peer_ranks: []Qwen4PeerRank = &.{};
        var peers_inited: usize = 0;
        errdefer {
            for (peer_ranks[0..peers_inited]) |*pr| {
                for (pr.snaps) |*ps| ps.deinit(allocator);
                allocator.free(pr.snaps);
                if (pr.radix) |*rt| rt.deinit();
                for (pr.slots) |*sl| {
                    allocator.free(sl.ple_conv_state);
                    allocator.free(sl.gdn_conv_state);
                    allocator.free(sl.gdn_rec_state);
                    allocator.free(sl.qsa_idx_k_ring);
                    allocator.free(sl.qsa_idx_k_comp);
                }
                allocator.free(pr.slots);
                if (pr.kv_offload) |*kvo| kvo.deinit();
                if (pr.owns_kv_q_copy) {
                    if (pr.kv_q_copy) |kc| device.destroyQueue(kc);
                }
                if (pr.kv_pager) |*kp| kp.deinit();
                device.freeMem(pr.zero_descs_buf);
                pr.scratch_arena.deinit(device);
                pr.state_arena.deinit(device);
                pr.w.deinit();
                device.freeSignal(pr.dev_idx, pr.drain_sig);
                device.freeSignal(pr.dev_idx, pr.sig);
                device.destroyQueue(pr.q);
            }
            if (peer_ranks.len > 0) allocator.free(peer_ranks);
        }

        var tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        tp_queues[0] = q;

        if (tp_world > 1) {
            peer_ranks = try allocator.alloc(Qwen4PeerRank, tp_world - 1);
            for (1..tp_world) |r| {
                const dev_idx: u32 = @intCast(r);
                const rq = try device.createQueue(dev_idx, .normal);
                errdefer device.destroyQueue(rq);
                const rsig = try device.allocSignal(dev_idx);
                errdefer device.freeSignal(dev_idx, rsig);
                const rdrain = try device.allocSignal(dev_idx);
                errdefer device.freeSignal(dev_idx, rdrain);
                const rk = try loadQwen4KernelsForDev(allocator, io, device, hsaco_dir, dev_idx);
                var rw = try Qwen4Weights.initFromPackSharded(allocator, device, dev_idx, mem_kind, pack_path, cfg, tp_world, @intCast(r));
                errdefer rw.deinit();
                var rr = try initRankResources(allocator, device, dev_idx, mem_kind, &rw, cfg, tp_world, false);
                errdefer rr.deinitAll(allocator, device);
                const rsnaps = try allocator.alloc(Qwen4PrefixSnapshot, snap_n);
                @memset(rsnaps, Qwen4PrefixSnapshot{});

                peer_ranks[r - 1] = .{
                    .dev_idx = dev_idx,
                    .q = rq,
                    .sig = rsig,
                    .drain_sig = rdrain,
                    .k = rk,
                    .w = rw,
                    .state_arena = rr.state_arena,
                    .scratch_arena = rr.scratch_arena,
                    .kv_pager = rr.kv_pager,
                    .radix = rr.radix,
                    .kv_q_copy = rr.kv_q_copy,
                    .owns_kv_q_copy = rr.owns_kv_q_copy,
                    .kv_offload = rr.kv_offload,
                    .snaps = rsnaps,
                    .scratch = rr.scratch,
                    .slots = rr.slots,
                    .zero_descs_buf = rr.zero_descs_buf,
                };
                tp_queues[r] = rq;
                peers_inited = r;
            }
        }

        eng.* = .{
            .allocator = allocator,
            .device = device,
            .q = q,
            .sig = sig,
            .drain_sig = drain_sig,
            .cfg = cfg,
            .k = kernels,
            .w = weights,
            .tp_world = tp_world,
            .tp_group = tp_group_opt,
            .owns_tp_group = owns_tp_group,
            .peer_ranks = peer_ranks,
            .tp_queues = tp_queues,
            .host_tp_logits = host_tp_logits,
            .state_arena = r0.state_arena,
            .scratch_arena = r0.scratch_arena,
            .kv_pager = r0.kv_pager,
            .qsa_ws = qsa_ws_opt,
            .radix = r0.radix,
            .kv_q_copy = r0.kv_q_copy,
            .owns_kv_q_copy = r0.owns_kv_q_copy,
            .kv_offload = r0.kv_offload,
            .snaps = snaps,
            .scratch = r0.scratch,
            .slots = r0.slots,
            .zero_descs_buf = r0.zero_descs_buf,
            .zero_descs_per_slot = r0.zero_descs_per_slot,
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
            .max_split_toks = r0.max_split_toks,
            .disk_ple_jobs = disk_ple_jobs,
            .disk_ple_reader = disk_ple_reader,
        };
        eng.ple_worker.w = &eng.w;
        eng.ple_worker.disk_reader = if (eng.disk_ple_reader) |*dr| dr else null;
        eng.setEosTokens(mc.eosTokenSlice());
        if (tp_world == 1 and
            cfg.enable_megakernel and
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
        for (self.peer_ranks, 0..) |*pr, pi| {
            if (pi < sw.peer_swapped_kv.len) {
                if (pr.kv_offload) |*kvo| {
                    kvo.freeSwappedSeq(self.allocator, &sw.peer_swapped_kv[pi]);
                }
            }
            if (pi < sw.peer_snaps.len) {
                sw.peer_snaps[pi].deinit(self.allocator);
            }
        }
        if (sw.peer_swapped_kv.len > 0) self.allocator.free(sw.peer_swapped_kv);
        if (sw.peer_snaps.len > 0) self.allocator.free(sw.peer_snaps);
        sw.history.deinit(self.allocator);
        sw.* = .{};
    }

    pub fn clearRadixCache(self: *Qwen4Engine) void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_offload.*) |*kvo| kvo.drainAll() catch {};
            if (rk.radix.*) |*rt| {
                if (rk.kv_pager.*) |*kp| {
                    const st: ?*KvOffloadMod.KvOffloadStore = if (rk.kv_offload.*) |*kvo| kvo else null;
                    _ = rt.clearAllWithOffload(kp, st);
                }
            }
        }
        for (self.snaps, 0..) |*ss, si| {
            if (ss.used) {
                ss.snap.deinit(self.allocator);
                for (self.peer_ranks) |*pr| {
                    pr.snaps[si].deinit(self.allocator);
                }
                ss.used = false;
                ss.last_used_seq = 0;
            }
        }
    }

    pub fn deinit(self: *Qwen4Engine) void {
        self.stopMegaWorker();
        self.ple_worker.stopAndJoin();
        var gpu_idle = true;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            self.device.submitBarrier(rk.q, &.{}, rk.drain_sig) catch {
                gpu_idle = false;
            };
        }
        if (self.mega_worker) |*mw| {
            mw.deinit(gpu_idle);
            self.mega_worker = null;
        }
        if (gpu_idle) {
            for (0..self.tp_world) |r| {
                const rk = self.rankAt(r);
                self.device.waitSignal(rk.q, rk.drain_sig, 5_000_000_000) catch {
                    gpu_idle = false;
                };
            }
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_offload.*) |*kvo| kvo.drainAll() catch {};
        }

        self.clearRadixCache();
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.radix.*) |*rt| rt.deinit();
        }
        self.allocator.free(self.snaps);
        for (self.peer_ranks) |*pr| {
            for (pr.snaps) |*ps| ps.deinit(self.allocator);
            self.allocator.free(pr.snaps);
        }

        for (self.waiting.items) |*wr| {
            if (wr.swapped) |*sw| self.freeSwappedState(sw);
            self.allocator.free(wr.prompt_tokens);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            for (rk.slots) |*sl| {
                sl.history.deinit(self.allocator);
                self.allocator.free(sl.ple_conv_state);
                self.allocator.free(sl.gdn_conv_state);
                self.allocator.free(sl.gdn_rec_state);
                self.allocator.free(sl.qsa_idx_k_ring);
                self.allocator.free(sl.qsa_idx_k_comp);
            }
            self.allocator.free(rk.slots);
        }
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
        if (self.host_tp_logits.len > 0) self.allocator.free(self.host_tp_logits);
        if (self.disk_ple_reader) |*dr| dr.deinit();
        if (self.owns_tp_group) {
            if (self.tp_group) |*tg| tg.deinit();
            self.tp_group = null;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*kvo| {
                kvo.deinit();
                pr.kv_offload = null;
            }
            if (pr.owns_kv_q_copy) {
                if (pr.kv_q_copy) |kc| self.device.destroyQueue(kc);
            }
            if (pr.kv_pager) |*kp| kp.deinit();
            if (gpu_idle) {
                pr.graph_cache.deinit();
                self.device.freeMem(pr.zero_descs_buf);
                pr.scratch_arena.deinit(self.device);
                pr.state_arena.deinit(self.device);
                pr.w.deinit();
                self.device.freeSignal(pr.dev_idx, pr.drain_sig);
                self.device.freeSignal(pr.dev_idx, pr.sig);
                self.device.destroyQueue(pr.q);
            }
        }
        if (self.peer_ranks.len > 0) self.allocator.free(self.peer_ranks);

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
        self.freeSequenceAllRanks(sl.slot_idx);
        for (0..self.tp_world) |r| {
            try self.zeroRankSlotState(self.rankAt(r), sl.slot_idx);
        }
    }

    fn zeroRankSlotState(self: *Qwen4Engine, rk: Qwen4RankView, slot_idx: usize) !void {
        const r_sl = &rk.slots[slot_idx];
        const base_idx = r_sl.slot_idx * self.zero_descs_per_slot;
        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(rk.zero_descs_buf.host_ptr.?));
        var n_descs: usize = 0;
        const groups = [_][]const arena_mod.VramSlice{
            r_sl.ple_conv_state,
            r_sl.gdn_conv_state,
            r_sl.gdn_rec_state,
            r_sl.qsa_idx_k_ring,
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
            .descs_va = rk.zero_descs_buf.va + base_idx * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, .{ .acquire = .system });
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

    fn readHostBufAt(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf, offset: usize) !void {
        if (dst.len == 0) return;
        if (buf.host_ptr) |hp| {
            @memcpy(dst, hp[offset .. offset + dst.len]);
        } else {
            try device.copyD2H(dst, buf, offset);
        }
    }

    fn readHostBuf(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf) !void {
        return readHostBufAt(device, dst, buf, 0);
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
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn_split, .{ len_i, h_kv, n_splits }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, q_sys);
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
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn, .{ len_i, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa), null, q_sys);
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
                .sel_blocks_va = ws.sel_blocks_pin.va + toff * @as(u64, max_sel) * 4,
                .sel_counts_va = ws.sel_counts_pin.va + toff * 4,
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
                    }
                }

                const avail_unpinned = ws.pool.cfg.num_vram_slots -| @as(u32, @intCast(ws.pool.pinnedSlotCount()));
                const cap_res = @min(avail_unpinned, max_sel);
                const n_res = ws.pool.preallocFreeSlots(ws.host_reserved_slots[0..cap_res]);
                if (n_res > 0) {
                    try writeHostBuf(self.device, ws.free_slots, std.mem.sliceAsBytes(ws.host_reserved_slots[0..n_res]));
                }

                const mpa = abi.Hix2Qwen4QsaMissPlanArgs{
                    .sel_blocks_va = ws.sel_blocks_pin.va + tok_idx * @as(u64, max_sel) * 4,
                    .sel_count_va = ws.sel_counts_pin.va + tok_idx * 4,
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

                const span_t: u32 = @min(seq_len_total_i, eff_budget);
                const use_split_ws = (span_t >= 128 and self.max_split_toks >= 1);
                if (use_split_ws) {
                    const n_splits: u32 = @min(@as(u32, 8), @max(@as(u32, 2), span_t / 64));
                    const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
                        .q_va = self.scratch.qsa_q.va + tok_idx * @as(u64, h_q * D) * 2,
                        .kv_pool_va = kv_pool_va,
                        .block_table_va = ws_bt_va,
                        .sel_blocks_va = ws.sel_blocks_pin.va + tok_idx * @as(u64, max_sel) * 4,
                        .sel_counts_va = ws.sel_counts_pin.va + tok_idx * 4,
                        .partial_ml_va = self.scratch.qsa_split_ml.va,
                        .partial_acc_va = self.scratch.qsa_split_acc.va,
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
                        .num_splits = n_splits,
                        .attn_scale = attn_scale_qsa,
                        .kv_mode = @intFromEnum(self.cfg.kv_mode),
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn_split, .{ 1, h_kv, n_splits }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, q_sys);
                    const qsa_red = abi.Hix2Qwen4QsaAttnReduceArgs{
                        .partial_ml_va = self.scratch.qsa_split_ml.va,
                        .partial_acc_va = self.scratch.qsa_split_acc.va,
                        .gate_va = self.scratch.qsa_gate.va + tok_idx * @as(u64, h_q * D) * 2,
                        .out_va = self.scratch.qsa_attn_out.va + tok_idx * @as(u64, h_q * D) * 2,
                        .m_tokens = 1,
                        .num_q_heads = h_q,
                        .head_dim = D,
                        .num_splits = n_splits,
                    };
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn_reduce, .{ 1, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_red), null, q_pipe);
                } else {
                    const qaa = abi.Hix2Qwen4QsaAttnArgs{
                        .q_va = self.scratch.qsa_q.va + tok_idx * @as(u64, h_q * D) * 2,
                        .gate_va = self.scratch.qsa_gate.va + tok_idx * @as(u64, h_q * D) * 2,
                        .kv_pool_va = kv_pool_va,
                        .block_table_va = ws_bt_va,
                        .sel_blocks_va = ws.sel_blocks_pin.va + tok_idx * @as(u64, max_sel) * 4,
                        .sel_counts_va = ws.sel_counts_pin.va + tok_idx * 4,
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
                    try self.device.submitKernelEx(self.q, self.k.qsa_attn, .{ 1, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa), null, q_sys);
                }
                try self.syncComputeQueue();

                var miss_buf: [1]u32 = .{0};
                try readHostBuf(self.device, std.mem.sliceAsBytes(&miss_buf), ws.miss_count);
                var cnt_buf: [1]u32 = .{0};
                try readHostBufAt(self.device, std.mem.sliceAsBytes(&cnt_buf), ws.sel_counts_pin, @intCast(tok_idx * 4));
                const sel_cnt: usize = @min(@as(usize, cnt_buf[0]), @as(usize, max_sel));
                if (sel_cnt > 0) {
                    try readHostBufAt(
                        self.device,
                        std.mem.sliceAsBytes(ws.host_sel_blocks[0..sel_cnt]),
                        ws.sel_blocks_pin,
                        @intCast(tok_idx * @as(u64, max_sel) * 4),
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
                                if (bi + 1 < items.len) try self.syncComputeQueue();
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

    fn submitDenseGemmEx(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        m_tokens: u32,
        k_cols: u32,
        segs_in: []const abi.Hix2DenseGemmSeg,
        force_64x128: bool,
        opts: hal.DispatchOpts,
    ) !void {
        const use_64 = force_64x128 or (m_tokens < 128);
        const bm: u32 = if (use_64) 64 else 128;
        const bn: u32 = 128;
        const ntm: u32 = (m_tokens + bm - 1) / bm;

        var args: abi.Hix2DenseGemmArgs = std.mem.zeroes(abi.Hix2DenseGemmArgs);
        args.m_tokens = m_tokens;
        args.k_cols = k_cols;
        args.n_seg = @intCast(segs_in.len);

        var g_cur: u32 = 0;
        for (segs_in, 0..) |sg, i| {
            const ntn: u32 = (sg.n_rows + bn - 1) / bn;
            const tiles = ntm * ntn;
            args.seg[i] = sg;
            args.seg[i].g_begin = g_cur;
            args.seg[i].g_end = g_cur + tiles;
            g_cur += tiles;
        }
        if (g_cur == 0) return;

        const kernel = if (use_64) rk.k.dense_gemm_64x128 else rk.k.dense_gemm_128x128;
        try self.device.submitKernelEx(rk.q, kernel, .{ g_cur, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    fn submitDenseEx(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        x_va: u64,
        w_va: u64,
        out_va: u64,
        m_tokens: u32,
        n_rows: u32,
        k_cols: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (m_tokens > 32 and n_rows >= 64 and (k_cols & 7) == 0) {
            const seg = [_]abi.Hix2DenseGemmSeg{.{
                .x_va = x_va,
                .w_va = w_va,
                .out_va = out_va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = n_rows,
                .ldx = k_cols,
                .ldo = n_rows,
                .out_f32 = 0,
            }};
            return self.submitDenseGemmEx(rk, m_tokens, k_cols, &seg, false, opts);
        }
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
        try self.device.submitKernelEx(rk.q, rk.k.dense_gemv, .{ (n_rows + 1) / 2, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    fn submitV5FwhtQuant(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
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
        try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null, opts);
    }

    fn submitV5DenseMatmul(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemv_a8, .{ g_r, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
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
            .out_va = if (sk > 1) rk.scratch.v5_splitk_partial.va else out_va,
            .pairs = m_tokens,
            .x_src_div = 1,
            .out_stride = if (sk > 1) d0.r_total else out_stride,
            .expert_mod = 1,
            .out_f32 = if (out_f32) 1 else 0,
            .split_k = sk,
        };
        if (sk > 1) {
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemm_a8_splitk, .{ gx, gy, sk }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
            const red_args = abi.Hix2V5SplitKReduceArgs{
                .partial_va = rk.scratch.v5_splitk_partial.va,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_splitk_reduce, .{ (d0.r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), null, q_pipe);
        } else {
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemm_a8, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
        }
    }

    fn submitV5Unrot(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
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
        try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
    }

    fn submitV5UnrotSubslice(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        buf_va: u64,
        m_tokens: u32,
        n_cols: u32,
        row_off: u32,
        out_stride: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const tiles_out = m_tokens * (n_cols >> 7);
        if (tiles_out == 0) return;
        const eff_stride: u32 = if (out_stride == n_cols and m_tokens == 1) 0 else out_stride;
        const u_args = abi.Hix2UnrotOut128Args{
            .in_va = buf_va,
            .out_va = buf_va,
            .m_tokens = m_tokens,
            .n_cols = n_cols,
            .row_off = row_off,
            .seed = abi.HIX2_SEED_ROW,
            .is_f32 = 0,
            .out_stride = eff_stride,
        };
        try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
    }

    fn submitW13Unrot(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        w13: V5WeightHandle,
        gu_va: u64,
        pairs: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (w13.desc0.rot_out <= 1) return;
        const inter_loc = rk.w.sh.inter_local;
        if (self.tp_world == 1) {
            try self.submitV5UnrotSubslice(rk, gu_va, pairs, 2 * inter_loc, w13.desc0.row_off, 2 * inter_loc, opts);
            return;
        }
        try self.submitV5UnrotSubslice(rk, gu_va, pairs, inter_loc, rk.w.sh.moe_w13_part_off, 2 * inter_loc, opts);
        try self.submitV5UnrotSubslice(rk, gu_va + @as(u64, inter_loc) * 2, pairs, inter_loc, rk.w.mc.intermediate_size + rk.w.sh.moe_w13_part_off, 2 * inter_loc, q_par);
    }

    fn submitV5Dense(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        x_va: u64,
        vh: V5WeightHandle,
        out_va: u64,
        m_tokens: u32,
        out_stride: u32,
        out_f32: bool,
    ) !void {
        try self.submitV5FwhtQuant(rk, x_va, vh, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tokens, q_pipe);
        try self.submitV5DenseMatmul(rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
        try self.submitV5Unrot(rk, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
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
        rk: Qwen4RankView,
        lw: *const LayerWeights,
        blk_in_va: u64,
        rids_va: u64,
        r_out_va: u64,
        m_tokens: u32,
        pairs: u32,
    ) !void {
        const mc = &rk.w.mc;
        const H: u32 = mc.hidden_size;
        const top_k: u32 = mc.num_experts_per_tok;
        const n_exp: u32 = mc.n_routed_experts;
        const inter: u32 = rk.w.sh.inter_local;
        const gr13: u32 = (2 * inter + 63) / 64;
        const gr2: u32 = (H + 63) / 64;
        const pair_q = lw.moe.w13.needs_pair_quant;
        const w13_x_src_div: u32 = if (pair_q) 1 else top_k;

        const fw13 = abi.Hix2FwhtQuantI8Args{
            .x_va = blk_in_va,
            .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
            .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
            .router_ids_va = if (pair_q) rids_va else 0,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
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
        try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ if (pair_q) pairs else m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null, q_pipe);

        if (m_tokens == 1) {
            const gv13 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .router_ids_va = rids_va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = pairs,
                .out_stride = 2 * inter,
                .expert_mod = n_exp,
                .x_src_div = w13_x_src_div,
                .out_f32 = 0,
                .use_slc = 1,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemv_a8, .{ gr13, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv13), null, q_pipe);
            try self.submitW13Unrot(rk, lw.moe.w13, rk.scratch.gu.va, pairs, q_pipe);

            const fw2 = abi.Hix2FwhtQuantI8Args{
                .x_va = rk.scratch.gu.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

            const gv2 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemv_a8, .{ gr2, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv2), null, q_pipe);
        } else {
            const sa = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = 32,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, q_pipe);
            const moe_grid_x: u32 = moeMaxCtas(pairs, n_exp, 32);

            const mm1 = abi.Hix2V5GemmA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .descs_va = lw.moe.w13.descs.va,
                .out_va = rk.scratch.gu.va,
                .pairs = pairs,
                .x_src_div = w13_x_src_div,
                .out_stride = 2 * inter,
                .expert_mod = n_exp,
                .out_f32 = 0,
                .split_k = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemm_a8, .{ moe_grid_x, (gr13 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
            try self.submitW13Unrot(rk, lw.moe.w13, rk.scratch.gu.va, pairs, q_pipe);

            const fw2 = abi.Hix2FwhtQuantI8Args{
                .x_va = rk.scratch.gu.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

            const mm2 = abi.Hix2V5GemmA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .descs_va = lw.moe.w2.descs.va,
                .out_va = r_out_va,
                .pairs = pairs,
                .x_src_div = 1,
                .out_stride = H,
                .expert_mod = n_exp,
                .out_f32 = 0,
                .split_k = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemm_a8, .{ moe_grid_x, (gr2 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null, q_pipe);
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
        rk: Qwen4RankView,
        state: *SharedStage,
        moe: LayerMoeWeights,
        m: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const mc = &rk.w.mc;
        const H: u32 = mc.hidden_size;
        const sh_inter: u32 = rk.w.sh.sh_inter_local;
        const up_matched = v5InputQuantMatches(moe.sh_gate, moe.sh_up);
        const up_i8_va = if (up_matched) rk.scratch.sh_x_i8.va else rk.scratch.aux_x_i8_0.va;
        const up_sc_va = if (up_matched) rk.scratch.sh_x_sc.va else rk.scratch.aux_x_sc_0.va;
        const sh_up_out_va = rk.scratch.sh_gu.va + @as(u64, sh_inter) * 2;

        switch (state.*) {
            .fwht_in => {
                try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, moe.sh_gate, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, m, opts);
                if (!up_matched) {
                    try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, moe.sh_up, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m, q_par);
                }
                state.* = .gate_up_mm;
            },
            .gate_up_mm => {
                const gate_sk = v5DenseUsesSplitK(moe.sh_gate, m);
                const up_sk = v5DenseUsesSplitK(moe.sh_up, m);
                if (gate_sk and up_sk) {
                    try self.submitV5DenseMatmul(rk, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, moe.sh_gate, rk.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                    state.* = .up_mm;
                } else {
                    if (gate_sk) {
                        try self.submitV5DenseMatmul(rk, up_i8_va, up_sc_va, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, opts);
                        try self.submitV5DenseMatmul(rk, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, moe.sh_gate, rk.scratch.sh_gu.va, m, 2 * sh_inter, false, q_par);
                    } else {
                        try self.submitV5DenseMatmul(rk, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, moe.sh_gate, rk.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                        try self.submitV5DenseMatmul(rk, up_i8_va, up_sc_va, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, q_par);
                    }
                    state.* = if (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1) .gate_up_unrot else .fwht_down;
                }
            },
            .up_mm => {
                try self.submitV5DenseMatmul(rk, up_i8_va, up_sc_va, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, opts);
                state.* = if (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1) .gate_up_unrot else .fwht_down;
            },
            .gate_up_unrot => {
                var used_first = false;
                if (moe.sh_gate.desc0.rot_out > 1) {
                    try self.submitV5Unrot(rk, moe.sh_gate, rk.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                    used_first = true;
                }
                if (moe.sh_up.desc0.rot_out > 1) {
                    try self.submitV5Unrot(rk, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, if (used_first) q_par else opts);
                }
                state.* = .fwht_down;
            },
            .fwht_down => {
                const fw_sh = abi.Hix2FwhtQuantI8Args{
                    .x_va = rk.scratch.sh_gu.va,
                    .inv_col_scale_va = moe.sh_down.desc0.inv_col_scale_va,
                    .experts_desc_va = 0,
                    .router_ids_va = 0,
                    .out_i8_va = rk.scratch.sh_x_i8.va,
                    .out_sc_va = rk.scratch.sh_x_sc.va,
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
                try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_sh), null, opts);
                state.* = .down_mm;
            },
            .down_mm => {
                try self.submitV5DenseMatmul(rk, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, moe.sh_down, rk.scratch.sh_out.va, m, H, false, opts);
                state.* = if (moe.sh_down.desc0.rot_out > 1) .down_unrot else .done;
            },
            .down_unrot => {
                try self.submitV5Unrot(rk, moe.sh_down, rk.scratch.sh_out.va, m, H, false, opts);
                state.* = .done;
            },
            .done => {},
        }
    }

    fn submitRoutedMoeOverlapped(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        lw: *const LayerWeights,
        m_tokens: u32,
        pairs: u32,
        sh_state: *SharedStage,
    ) !void {
        const mc = &rk.w.mc;
        const H: u32 = mc.hidden_size;
        const top_k: u32 = mc.num_experts_per_tok;
        const n_exp: u32 = mc.n_routed_experts;
        const inter: u32 = rk.w.sh.inter_local;
        const gr13: u32 = (2 * inter + 63) / 64;
        const gr2: u32 = (H + 63) / 64;
        const pair_q = lw.moe.w13.needs_pair_quant;
        const w13_x_src_div: u32 = if (pair_q) 1 else top_k;

        const fw13 = abi.Hix2FwhtQuantI8Args{
            .x_va = rk.scratch.blk_in.va,
            .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
            .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
            .router_ids_va = if (pair_q) rk.scratch.rids.va else 0,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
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
        try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ if (pair_q) pairs else m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw13), null, q_pipe);

        if (m_tokens == 1) {
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);

            const gv13 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = pairs,
                .out_stride = 2 * inter,
                .expert_mod = n_exp,
                .x_src_div = w13_x_src_div,
                .out_f32 = 0,
                .use_slc = 1,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemv_a8, .{ gr13, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv13), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);

            if (lw.moe.w13.desc0.rot_out > 1) {
                try self.submitW13Unrot(rk, lw.moe.w13, rk.scratch.gu.va, pairs, q_pipe);
                try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);
            }

            const fw2 = abi.Hix2FwhtQuantI8Args{
                .x_va = rk.scratch.gu.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);

            const gv2 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.r_out.va,
                .m_tokens = pairs,
                .out_stride = H,
                .expert_mod = n_exp,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = 1,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemv_a8, .{ gr2, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gv2), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);
        } else {
            const sa = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rk.scratch.rids.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = 32,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, q_par);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);
            const moe_grid_x: u32 = moeMaxCtas(pairs, n_exp, 32);

            const mm1 = abi.Hix2V5GemmA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .descs_va = lw.moe.w13.descs.va,
                .out_va = rk.scratch.gu.va,
                .pairs = pairs,
                .x_src_div = w13_x_src_div,
                .out_stride = 2 * inter,
                .expert_mod = n_exp,
                .out_f32 = 0,
                .split_k = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemm_a8, .{ moe_grid_x, (gr13 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);

            if (lw.moe.w13.desc0.rot_out > 1) {
                try self.submitW13Unrot(rk, lw.moe.w13, rk.scratch.gu.va, pairs, q_pipe);
                try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);
            }

            const fw2 = abi.Hix2FwhtQuantI8Args{
                .x_va = rk.scratch.gu.va,
                .inv_col_scale_va = 0,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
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
            try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);

            const mm2 = abi.Hix2V5GemmA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .descs_va = lw.moe.w2.descs.va,
                .out_va = rk.scratch.r_out.va,
                .pairs = pairs,
                .x_src_div = 1,
                .out_stride = H,
                .expert_mod = n_exp,
                .out_f32 = 0,
                .split_k = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_gemm_a8, .{ moe_grid_x, (gr2 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);
        }

        if (lw.moe.w2.desc0.rot_out > 1) {
            const ur2 = abi.Hix2UnrotOut128Args{
                .in_va = rk.scratch.r_out.va,
                .out_va = rk.scratch.r_out.va,
                .m_tokens = pairs,
                .n_cols = H,
                .row_off = lw.moe.w2.desc0.row_off,
                .seed = abi.HIX2_SEED_ROW,
                .is_f32 = 0,
                .out_stride = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null, q_pipe);
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_par);
        }

        while (sh_state.* != .done) {
            try self.advanceSharedExpert(rk, sh_state, lw.moe, m_tokens, q_pipe);
        }
    }

    fn submitHcDownUp(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        down_va: u64,
        inj_va: u64,
        up_va: u64,
        out_va: u64,
        m: u32,
    ) !void {
        const mc = &rk.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const R_hc: u32 = mc.hc_lowrank;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));

        if (m > 32 and (HCH & 7) == 0 and (R_hc & 7) == 0) {
            var segs_buf: [2]abi.Hix2DenseGemmSeg = undefined;
            segs_buf[0] = .{
                .x_va = rk.scratch.s_hat.va,
                .w_va = down_va,
                .out_va = rk.scratch.hc_u.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = R_hc,
                .ldx = HCH,
                .ldo = R_hc,
                .out_f32 = 0,
            };
            const n_down_segs: usize = if (inj_va != 0) blk: {
                segs_buf[1] = .{
                    .x_va = rk.scratch.s_hat.va,
                    .w_va = inj_va,
                    .out_va = rk.scratch.hc_inj.va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = HC,
                    .ldx = HCH,
                    .ldo = HC,
                    .out_f32 = 0,
                };
                break :blk 2;
            } else 1;
            try self.submitDenseGemmEx(rk, m, HCH, segs_buf[0..n_down_segs], false, q_pipe);

            const sda = abi.Hix2Qwen4HcSiluDivArgs{
                .x_io_va = rk.scratch.hc_u.va,
                .m_tokens = m,
                .dim = R_hc,
                .inv_scale = inv_hc,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_silu_div, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sda), null, q_pipe);

            // Scratch `ple_key` (`max_m * HCH * 2`) is dead outside the PLE gate phase.
            const up_seg = [_]abi.Hix2DenseGemmSeg{.{
                .x_va = rk.scratch.hc_u.va,
                .w_va = up_va,
                .out_va = rk.scratch.ple_key.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = HCH,
                .ldx = R_hc,
                .ldo = HCH,
                .out_f32 = 0,
            }};
            try self.submitDenseGemmEx(rk, m, R_hc, &up_seg, false, q_pipe);

            const gma = abi.Hix2Qwen4HcGateMixArgs{
                .s_hat_va = rk.scratch.s_hat.va,
                .g_logits_va = rk.scratch.ple_key.va,
                .out_va = out_va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_gate_mix, .{ m, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gma), null, q_pipe);
            return;
        }

        const inj_rows: u32 = if (inj_va != 0) HC else 0;
        const dsi = abi.Hix2Qwen4HcDownSiluInjArgs{
            .s_hat_va = rk.scratch.s_hat.va,
            .down_w_va = down_va,
            .inj_w_va = inj_va,
            .hc_u_out_va = rk.scratch.hc_u.va,
            .hc_inj_out_va = if (inj_va != 0) rk.scratch.hc_inj.va else 0,
            .m_tokens = m,
            .r_hc = R_hc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj, .{ (R_hc + inj_rows + 1) / 2, m, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);

        const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
            .s_hat_va = rk.scratch.s_hat.va,
            .hc_u_va = rk.scratch.hc_u.va,
            .up_w_va = up_va,
            .out_va = out_va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix, .{ (H + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm), null, q_pipe);
    }

    fn submitHcSublayerIn(self: *Qwen4Engine, rk: Qwen4RankView, hc: LayerHcWeights, m: u32) !void {
        const mc = &rk.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;

        const na = abi.Hix2Qwen4HcNormArgs{
            .x_va = rk.scratch.s.va,
            .weight_va = hc.norm.va,
            .out_va = rk.scratch.s_hat.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .eps = mc.rms_norm_eps,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null, q_pipe);
        try self.submitHcDownUp(rk, hc.down.va, hc.inj.va, hc.up.va, rk.scratch.blk_in.va, m);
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
    fn submitGdnQkvUnrot(
        self: *Qwen4Engine,
        rk: Qwen4RankView,
        gw: LayerGdnWeights,
        m_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        if (gw.qkv.desc0.rot_out <= 1) return;
        const sh = rk.w.sh;
        if (self.tp_world == 1) {
            try self.submitV5Unrot(rk, gw.qkv, rk.scratch.gdn_qkv.va, m_tokens, sh.c_gdn_local, false, opts);
            return;
        }
        const k_bytes: u64 = @as(u64, sh.k_dim_local) * 2;
        try self.submitV5UnrotSubslice(rk, rk.scratch.gdn_qkv.va, m_tokens, sh.k_dim_local, sh.gdn_q_row_off, sh.c_gdn_local, opts);
        try self.submitV5UnrotSubslice(rk, rk.scratch.gdn_qkv.va + k_bytes, m_tokens, sh.k_dim_local, sh.gdn_k_row_off, sh.c_gdn_local, q_par);
        try self.submitV5UnrotSubslice(rk, rk.scratch.gdn_qkv.va + 2 * k_bytes, m_tokens, sh.v_dim_local, sh.gdn_v_row_off, sh.c_gdn_local, q_par);
    }

    pub fn forwardBatch(
        self: *Qwen4Engine,
        items: []const BatchSeqItem,
        out_tokens: []u32,
    ) !void {
        if (items.len == 0 or items.len > self.cfg.max_active_seqs or out_tokens.len < items.len) {
            return error.InvalidBatchSize;
        }
        @memset(out_tokens[0..items.len], 0);

        if (self.tp_world == 1 and
            self.cfg.enable_megakernel and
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

        const w: usize = @intCast(self.tp_world);
        const mc = &self.w.mc;
        const max_seq: u32 = self.cfg.max_seq_len;
        var m_tot: u32 = 0;
        var n_sample: u32 = 0;
        var any_stochastic = false;
        for (items, 0..) |it, bi| {
            const len_i: u32 = @intCast(it.tokens.len);
            if (len_i == 0 or m_tot + len_i > self.cfg.max_chunk) return error.InvalidChunkSize;
            self.batch_tok_offs[bi] = m_tot;
            @memcpy(self.host_batch_toks[m_tot .. m_tot + len_i], it.tokens);
            m_tot += len_i;
            if (it.do_sample) {
                self.batch_sample_idx[n_sample] = @intCast(bi);
                n_sample += 1;
                if (it.sampling.temperature > 0.0) any_stochastic = true;
            }
        }

        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
        const d_k: u32 = mc.linear_key_head_dim;
        const d_v: u32 = mc.linear_value_head_dim;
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

        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| {
                for (items) |it| {
                    try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, it.tokens.len);
                }
                try kp.syncTablesToDevice(self.device, rk.state_arena);
            }
            try rk.scratch_arena.copyIn(self.device, rk.scratch.tok_ids, std.mem.sliceAsBytes(self.host_batch_toks[0..m_tot]));
        }

        const ple_dim: usize = mc.ple_embed_dim;
        const ple_e_stride: usize = pleEStrideBytes(m_tot, ple_dim);
        var ple_buf_used: u8 = 0;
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
                ple_buf_used = buf_idx;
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
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try rk.scratch_arena.copyIn(self.device, rk.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
                }
            }
        }

        const can_use_graph = self.cfg.enable_graphs and (self.tp_world == 1 or !any_stochastic) and self.w.expert_pager == null and self.qsa_ws == null and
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
        var tp_entries: [abi.HIX2_TP_MAX_WORLD]*Qwen4GraphEntry = undefined;
        var tp_capturing: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
        errdefer if (active_capture) {
            for (0..w) |r| {
                if (tp_capturing[r]) {
                    self.device.endGraphCapture(self.rankAt(r).q) catch {};
                    tp_entries[r].graph.deinit();
                    tp_entries[r].valid = false;
                }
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
            var all_hit = true;
            for (0..w) |r| {
                if (self.rankGraphCache(r).find(g_key)) |entry| {
                    tp_entries[r] = entry;
                } else {
                    all_hit = false;
                    break;
                }
            }
            if (all_hit) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    tp_entries[r].graph.applyPatches(pos_arr[0..items.len], rand_arr[0..items.len]);
                    try self.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                }
                self.graph_hits += 1;
                graph_replayed = true;
            } else {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    tp_entries[r] = try self.rankGraphCache(r).allocSlot(self.allocator, self.device, rk.dev_idx, g_key);
                    try self.device.beginGraphCapture(rk.q, &tp_entries[r].graph);
                    tp_capturing[r] = true;
                }
                active_capture = true;
            }
        }

        if (!graph_replayed) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const em_args = abi.Hix2Qwen4EmbedInt8Args{
                .tok_ids_va = rk.scratch.tok_ids.va,
                .row_i8_va = rk.w.embed_row_i8.va,
                .row_scale_va = rk.w.embed_row_scale.va,
                .out_f16_va = rk.scratch.x.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .vocab_size = vocab_size,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.embed_int8, .{ m_tot, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, q_pipe);

            const exp_args = abi.Hix2Qwen4HcExpandArgs{
                .x_va = rk.scratch.x.va,
                .out_va = rk.scratch.s.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .hc_count = HC,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_expand, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&exp_args), null, q_pipe);
        }

        var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            sub_out_vas[r] = self.rankAt(r).scratch.sub_out.va;
        }

        const num_layers = self.w.layers.len;
        for (0..num_layers) |l| {
            // 1. Optional PLE + 2. Attention mHC input + GDN/QSA per rank
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                const sh = rk.w.sh;
                const h_k: u32 = sh.h_k_local;
                const h_v: u32 = sh.h_v_local;
                const c_gdn: u32 = sh.c_gdn_local;
                const vdim: u32 = sh.v_dim_local;
                const h_q: u32 = sh.h_q_local;
                const h_kv: u32 = sh.h_kv_local;

                if (lw.ple) |*pw| {
                    const ple_e_base_va = if (ple_async_active) self.ple_worker.ple_stage_vas[r][ple_buf_used] else rk.scratch.ple_e.va;
                    const ple_e_va: u64 = ple_e_base_va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
                    var key_opts = q_pipe;
                    var val_opts = q_par;
                    if (ple_async_active) {
                        const sig_p = self.ple_worker.pleSig(r, lw.ple_idx);
                        const ready_val = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(sig_p.host_ptr.?))), .acquire);
                        if (active_capture or ready_val != 0) {
                            try self.device.submitBarrier(rk.q, &.{sig_p}, null);
                        }
                        key_opts = .{ .barrier = true, .acquire = .system, .flush_doorbell = false };
                        val_opts = .{ .barrier = false, .acquire = .system, .flush_doorbell = false };
                    }
                    try self.submitDenseEx(rk, ple_e_va, pw.key_proj.va, rk.scratch.ple_key.va, m_tot, HCH, mc.ple_embed_dim, key_opts);
                    try self.submitDenseEx(rk, ple_e_va, pw.value_proj.va, rk.scratch.ple_val.va, m_tot, H, mc.ple_embed_dim, val_opts);

                    const pga = abi.Hix2Qwen4PleGateArgs{
                        .h_in_va = rk.scratch.s.va,
                        .key_va = rk.scratch.ple_key.va,
                        .value_va = rk.scratch.ple_val.va,
                        .norm_key_w_va = pw.norm_key.va,
                        .norm_query_w_va = pw.norm_query.va,
                        .norm_conv_w_va = pw.norm_conv.va,
                        .gated_out_va = rk.scratch.ple_gated.va,
                        .conv_in_out_va = rk.scratch.ple_conv_in.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .hc_count = HC,
                        .eps = mc.rms_norm_eps,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.ple_gate, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pga), null, q_pipe);

                    for (items, 0..) |it, bi| {
                        const row_off: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
                        const pca = abi.Hix2Qwen4PleConvAddArgs{
                            .h_io_va = rk.scratch.s.va + row_off,
                            .gated_va = rk.scratch.ple_gated.va + row_off,
                            .conv_in_va = rk.scratch.ple_conv_in.va + row_off,
                            .conv_w_va = pw.conv1d.va,
                            .conv_state_io_va = rk.slots[it.sl.slot_idx].ple_conv_state[lw.ple_idx].va,
                            .m_tokens = @intCast(it.tokens.len),
                            .total_dim = HCH,
                            .kernel_size = mc.ple_conv_kernel_size,
                            .dilation = @max(@as(u32, 1), mc.ngram_size),
                            .update_state = 1,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.ple_conv_add, .{ HCH / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca), null, if (bi == 0) q_pipe else q_par);
                    }
                }

                try self.submitHcSublayerIn(rk, lw.attn_hc, m_tot);

                switch (lw.attn) {
                    .gdn => |*gw| {
                        const z_matched = v5InputQuantMatches(gw.qkv, gw.z);
                        const z_i8_va = if (z_matched) rk.scratch.x_i8.va else rk.scratch.aux_x_i8_0.va;
                        const z_sc_va = if (z_matched) rk.scratch.x_sc.va else rk.scratch.aux_x_sc_0.va;

                        try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, gw.qkv, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_pipe);
                        if (!z_matched) {
                            try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, gw.z, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m_tot, q_par);
                        }
                        try self.submitDenseEx(rk, rk.scratch.blk_in.va, gw.in_proj_a.va, rk.scratch.gdn_a.va, m_tot, h_v, H, q_par);
                        try self.submitDenseEx(rk, rk.scratch.blk_in.va, gw.in_proj_b.va, rk.scratch.gdn_b.va, m_tot, h_v, H, q_par);

                        const qkv_sk = v5DenseUsesSplitK(gw.qkv, m_tot);
                        const z_sk = v5DenseUsesSplitK(gw.z, m_tot);
                        if (qkv_sk and z_sk) {
                            try self.submitV5DenseMatmul(rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, gw.qkv, rk.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_pipe);
                            try self.submitV5DenseMatmul(rk, z_i8_va, z_sc_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
                        } else if (qkv_sk) {
                            try self.submitV5DenseMatmul(rk, z_i8_va, z_sc_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
                            try self.submitV5DenseMatmul(rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, gw.qkv, rk.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_par);
                        } else {
                            try self.submitV5DenseMatmul(rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, gw.qkv, rk.scratch.gdn_qkv.va, m_tot, c_gdn, false, q_pipe);
                            try self.submitV5DenseMatmul(rk, z_i8_va, z_sc_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_par);
                        }

                        const qkv_rot = gw.qkv.desc0.rot_out > 1;
                        const z_rot = gw.z.desc0.rot_out > 1;
                        if (qkv_rot) {
                            try self.submitGdnQkvUnrot(rk, gw.*, m_tot, q_pipe);
                            if (z_rot) try self.submitV5Unrot(rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_par);
                        } else if (z_rot) {
                            try self.submitV5Unrot(rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
                        }
                        const gca0_opts = if (!qkv_rot and z_rot) q_par else q_pipe;
                        for (items, 0..) |it, bi| {
                            const gca = abi.Hix2Qwen4GdnConvSiluArgs{
                                .qkv_io_va = rk.scratch.gdn_qkv.va + @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2,
                                .conv_w_va = gw.conv1d.va,
                                .conv_state_io_va = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va,
                                .m_tokens = @intCast(it.tokens.len),
                                .channels = c_gdn,
                                .kernel_size = mc.linear_conv_kernel_dim,
                                .update_state = 1,
                            };
                            try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu, .{ c_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null, if (bi == 0) gca0_opts else q_par);
                        }

                        for (items, 0..) |it, bi| {
                            const toff: u64 = self.batch_tok_offs[bi];
                            const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                                .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                                .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                                .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                                .a_log_va = gw.a_log.va,
                                .dt_bias_va = gw.dt_bias.va,
                                .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                                .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                                .m_tokens = @intCast(it.tokens.len),
                                .num_k_heads = h_k,
                                .num_v_heads = h_v,
                                .head_dim = d_v,
                                .update_state = 1,
                                .eps = mc.rms_norm_eps,
                                .q_scale = q_scale_gdn,
                                .pad = 0,
                            };
                            try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence, .{ h_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, if (bi == 0) q_pipe else q_par);
                        }

                        const gna = abi.Hix2Qwen4GdnNormGateArgs{
                            .y_raw_va = rk.scratch.gdn_y_raw.va,
                            .z_va = rk.scratch.gdn_z.va,
                            .norm_w_va = gw.norm.va,
                            .out_va = rk.scratch.gdn_out.va,
                            .m_tokens = m_tot,
                            .num_v_heads = h_v,
                            .head_dim = d_v,
                            .output_gate_type = @intFromEnum(mc.output_gate_type),
                            .eps = mc.rms_norm_eps,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate, .{ h_v, m_tot, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gna), null, q_pipe);
                        try self.submitV5Dense(rk, rk.scratch.gdn_out.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false);
                    },
                    .qsa => |*qw| {
                        const k_match_q = v5InputQuantMatches(qw.q, qw.k);
                        const k_i8_va = if (k_match_q) rk.scratch.x_i8.va else rk.scratch.aux_x_i8_0.va;
                        const k_sc_va = if (k_match_q) rk.scratch.x_sc.va else rk.scratch.aux_x_sc_0.va;
                        const v_match_q = v5InputQuantMatches(qw.q, qw.v);
                        const v_match_k = (!k_match_q) and v5InputQuantMatches(qw.k, qw.v);
                        const v_i8_va = if (v_match_q) rk.scratch.x_i8.va else if (v_match_k) rk.scratch.aux_x_i8_0.va else rk.scratch.aux_x_i8_1.va;
                        const v_sc_va = if (v_match_q) rk.scratch.x_sc.va else if (v_match_k) rk.scratch.aux_x_sc_0.va else rk.scratch.aux_x_sc_1.va;

                        try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, qw.q, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_pipe);
                        if (!k_match_q) {
                            try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, qw.k, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m_tot, q_par);
                        }
                        if (!v_match_q and !v_match_k) {
                            try self.submitV5FwhtQuant(rk, rk.scratch.blk_in.va, qw.v, rk.scratch.aux_x_i8_1.va, rk.scratch.aux_x_sc_1.va, m_tot, q_par);
                        }
                        try self.submitDenseEx(rk, rk.scratch.blk_in.va, qw.idx_qk.va, rk.scratch.qsa_idx_qk.va, m_tot, (i_h + 1) * i_d, H, q_par);

                        var splitk_busy = false;
                        const q_sk = v5DenseUsesSplitK(qw.q, m_tot);
                        const k_sk = v5DenseUsesSplitK(qw.k, m_tot);
                        const v_sk = v5DenseUsesSplitK(qw.v, m_tot);
                        try self.submitV5DenseMatmul(rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, qw.q, rk.scratch.qsa_q_gate.va, m_tot, h_q * 2 * D, false, q_pipe);
                        splitk_busy = q_sk;
                        const k_opts = if (k_sk and splitk_busy) q_pipe else q_par;
                        try self.submitV5DenseMatmul(rk, k_i8_va, k_sc_va, qw.k, rk.scratch.qsa_k.va, m_tot, h_kv * D, false, k_opts);
                        if (k_sk) splitk_busy = true;
                        const v_opts = if (v_sk and splitk_busy) q_pipe else q_par;
                        try self.submitV5DenseMatmul(rk, v_i8_va, v_sc_va, qw.v, rk.scratch.qsa_v.va, m_tot, h_kv * D, false, v_opts);

                        for (items, 0..) |it, bi| {
                            const toff: u64 = self.batch_tok_offs[bi];
                            const len_i: u32 = @intCast(it.tokens.len);
                            const r_sl = &rk.slots[it.sl.slot_idx];
                            const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
                                .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
                                .q_ln_w_va = qw.idx_q_ln.va,
                                .k_ln_w_va = qw.idx_k_ln.va,
                                .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                                .k_raw_ring_va = r_sl.qsa_idx_k_ring[lw.sub_idx].va,
                                .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .idx_n_heads = i_h,
                                .idx_head_dim = i_d,
                                .compress_ratio = i_comp,
                                .rotary_dim = rot_dim,
                                .rope_theta = mc.rope_theta,
                                .eps = mc.rms_norm_eps,
                            };
                            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep, .{ len_i, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
                            if (active_capture) try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                        }

                        var q3_first = true;
                        if (qw.q.desc0.rot_out > 1) {
                            try self.submitV5Unrot(rk, qw.q, rk.scratch.qsa_q_gate.va, m_tot, h_q * 2 * D, false, q_pipe);
                            q3_first = false;
                        }
                        if (qw.k.desc0.rot_out > 1) {
                            try self.submitV5Unrot(rk, qw.k, rk.scratch.qsa_k.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
                            q3_first = false;
                        }
                        if (qw.v.desc0.rot_out > 1) {
                            try self.submitV5Unrot(rk, qw.v, rk.scratch.qsa_v.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
                            q3_first = false;
                        }
                        for (items, 0..) |it, bi| {
                            const toff: u64 = self.batch_tok_offs[bi];
                            const len_i: u32 = @intCast(it.tokens.len);
                            const r_sl = &rk.slots[it.sl.slot_idx];
                            const rc_ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
                                .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
                                .q_ln_w_va = qw.idx_q_ln.va,
                                .k_ln_w_va = qw.idx_k_ln.va,
                                .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                                .k_raw_ring_va = r_sl.qsa_idx_k_ring[lw.sub_idx].va,
                                .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                                .m_tokens = len_i,
                                .pos_start = it.pos_start,
                                .idx_n_heads = i_h,
                                .idx_head_dim = i_d,
                                .compress_ratio = i_comp,
                                .rotary_dim = rot_dim,
                                .rope_theta = mc.rope_theta,
                                .eps = mc.rms_norm_eps,
                            };
                            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rc_ipa), null, if (q3_first and bi == 0) q_pipe else q_par);
                            if (active_capture) try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                        }

                        if (r == 0 and self.qsa_ws != null) {
                            try self.runQsaLayerWorkingSet(&self.qsa_ws.?, lw.*, qw.*, items);
                        } else {
                        const kp = &(rk.kv_pager.*.?);
                        const qsa_kv_va = kp.kv_pool_slices[lw.sub_idx].va;
                        const max_blks_per_seq: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);

                        for (items, 0..) |it, bi| {
                            const toff: u64 = self.batch_tok_offs[bi];
                            const len_i: u32 = @intCast(it.tokens.len);
                            const r_sl = &rk.slots[it.sl.slot_idx];
                            const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                                @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
                            const qpa = abi.Hix2Qwen4QsaPrepArgs{
                                .q_gate_va = rk.scratch.qsa_q_gate.va + toff * @as(u64, h_q * 2 * D) * 2,
                                .k_va = rk.scratch.qsa_k.va + toff * @as(u64, h_kv * D) * 2,
                                .v_va = rk.scratch.qsa_v.va + toff * @as(u64, h_kv * D) * 2,
                                .q_norm_w_va = qw.q_norm.va,
                                .k_norm_w_va = qw.k_norm.va,
                                .q_out_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                .gate_out_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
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
                            try self.device.submitKernelEx(rk.q, rk.k.qsa_prep, .{ len_i, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, if (bi == 0) q_pipe else q_par);
                            if (active_capture) try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "pos_start"), .pos_u32);

                            const seq_len_total_i: u32 = it.pos_start + len_i;
                            if (seq_len_total_i > eff_budget) {
                                const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                                    .q_idx_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                                    .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                                    .scores_scratch_va = rk.scratch.qsa_scores.va + toff * qsa_score_stride * 4,
                                    .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4,
                                    .sel_counts_va = rk.scratch.qsa_sel_counts.va + toff * 4,
                                    .m_tokens = len_i,
                                    .pos_start = it.pos_start,
                                    .seq_len_total = seq_len_total_i,
                                    .idx_n_heads = i_h,
                                    .idx_head_dim = i_d,
                                    .compress_ratio = i_comp,
                                    .max_sel_blocks = max_sel,
                                    .idx_scale = idx_scale_qsa,
                                };
                                try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk, .{ len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_par);
                                if (active_capture) {
                                    try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                                    try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                                }
                            }
                        }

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
                                    .q_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                    .kv_pool_va = qsa_kv_va,
                                    .block_table_va = qsa_bt_va,
                                    .sel_blocks_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                                    .sel_counts_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                                    .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, soff) * split_ml_tok_bytes,
                                    .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, soff) * split_acc_tok_bytes,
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
                                try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_split, .{ len_i, h_kv, n_splits }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, if (q5_first) q_pipe else q_par);
                                if (active_capture) {
                                    try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "pos_start"), .pos_u32);
                                    try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "seq_len_total"), .seq_len_u32);
                                }
                                q5_first = false;
                            } else {
                                if (bi < split_cnts.len) split_cnts[bi] = 0;
                                const qaa = abi.Hix2Qwen4QsaAttnArgs{
                                    .q_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                                    .gate_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                                    .kv_pool_va = qsa_kv_va,
                                    .block_table_va = qsa_bt_va,
                                    .sel_blocks_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                                    .sel_counts_va = if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                                    .out_va = rk.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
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
                                try self.device.submitKernelEx(rk.q, rk.k.qsa_attn, .{ len_i, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa), null, if (q5_first) q_pipe else q_par);
                                if (active_capture) {
                                    try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "pos_start"), .pos_u32);
                                    try tp_entries[r].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "seq_len_total"), .seq_len_u32);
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
                                    .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, soff) * split_ml_tok_bytes,
                                    .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, soff) * split_acc_tok_bytes,
                                    .gate_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                                    .out_va = rk.scratch.qsa_attn_out.va + toff * @as(u64, h_q * D) * 2,
                                    .m_tokens = len_i,
                                    .num_q_heads = h_q,
                                    .head_dim = D,
                                    .num_splits = n_splits,
                                };
                                try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_reduce, .{ len_i, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_red), null, if (first_red) q_pipe else q_par);
                                first_red = false;
                            }
                        }
                        }
                        try self.submitV5Dense(rk, rk.scratch.qsa_attn_out.va, qw.o, rk.scratch.sub_out.va, m_tot, H, false);
                    },
                }
            }

            if (w > 1) {
                try self.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tot) * @as(usize, H), self.tp_queues[0..w]);
            }

            // Attention HC combine + 3. MoE mHC input + Router
            var sh_states: [abi.HIX2_TP_MAX_WORLD]SharedStage = @splat(.fwht_in);
            const pairs: u32 = m_tot * top_k;
            const want_lookahead = self.cfg.moe_lookahead and (m_tot == 1) and (l + 1 < num_layers);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                const attn_ca = abi.Hix2Qwen4HcCombineArgs{
                    .s_io_va = rk.scratch.s.va,
                    .sublayer_out_va = rk.scratch.sub_out.va,
                    .inj_logits_va = rk.scratch.hc_inj.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .hc_count = HC,
                    .inv_hc = inv_hc,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&attn_ca), null, q_pipe);

                try self.submitHcSublayerIn(rk, lw.mlp_hc, m_tot);

                const ra = abi.Hix2Qwen4RouterTopk8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = lw.moe.gate.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                    .pad = 0,
                };
                if (self.w.expert_pager != null) {
                    try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
                    if (want_lookahead) {
                        const pra = abi.Hix2Qwen4RouterTopk8Args{
                            .x_va = rk.scratch.blk_in.va,
                            .gate_w_va = rk.w.layers[l + 1].moe.gate.va,
                            .out_ids_va = rk.scratch.pred_rids.va,
                            .out_weights_va = rk.scratch.pred_rwts.va,
                            .m_tokens = 1,
                            .hidden_size = H,
                            .num_experts = n_exp,
                            .top_k = top_k,
                            .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pra), null, q_par);
                    }
                    try self.advanceSharedExpert(rk, &sh_states[r], lw.moe, m_tot, q_par);
                    try self.device.submitBarrier(rk.q, &.{}, rk.drain_sig);
                    while (sh_states[r] != .done) {
                        try self.advanceSharedExpert(rk, &sh_states[r], lw.moe, m_tot, q_pipe);
                    }
                    self.device.flushQueue(rk.q);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
                    try self.advanceSharedExpert(rk, &sh_states[r], lw.moe, m_tot, q_par);
                }
            }

            var use_per_tok_fallback = false;
            if (self.w.expert_pager) |*ep0| {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.waitSignal(rk.q, rk.drain_sig, 10_000_000_000);
                }
                try self.device.copyD2H(std.mem.sliceAsBytes(self.host_rids[0..pairs]), self.scratch_arena.buf, self.scratch.rids.offset);
                if (want_lookahead) {
                    try self.device.copyD2H(std.mem.sliceAsBytes(self.host_pred_rids[0..top_k]), self.scratch_arena.buf, self.scratch.pred_rids.offset);
                }
                const uniq_n = dedupU32Into(self.host_rids[0..pairs], self.host_uniq_eids);
                if (uniq_n <= ep0.layerVramSlots(l)) {
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        var ep_r = &(rk.w.expert_pager.?);
                        try ep_r.prepareLayerExperts(l, self.host_uniq_eids[0..uniq_n], rk.q);
                        if (want_lookahead) {
                            try ep_r.prefetchLayerExperts(l + 1, self.host_pred_rids[0..top_k]);
                        }
                    }
                } else {
                    use_per_tok_fallback = true;
                }
            }

            if (use_per_tok_fallback) {
                for (0..m_tot) |ti| {
                    const tok_rids = self.host_rids[@as(usize, @intCast(ti)) * top_k ..][0..top_k];
                    const u_tok = dedupU32Into(tok_rids, self.host_uniq_eids);
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        const lw = &rk.w.layers[l];
                        var ep_r = &(rk.w.expert_pager.?);
                        try ep_r.prepareLayerExperts(l, self.host_uniq_eids[0..u_tok], rk.q);
                        const blk_ti_va = rk.scratch.blk_in.va + @as(u64, ti) * H * 2;
                        const rids_ti_va = rk.scratch.rids.va + @as(u64, ti) * top_k * 4;
                        const rout_ti_va = rk.scratch.r_out.va + @as(u64, ti) * top_k * H * 2;
                        try self.submitRoutedMoeTokenSlice(rk, lw, blk_ti_va, rids_ti_va, rout_ti_va, 1, top_k);
                        try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                    }
                    for (0..w) |r| {
                        const rk = self.rankAt(r);
                        try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                    }
                }
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const lw = &rk.w.layers[l];
                    while (sh_states[r] != .done) {
                        try self.advanceSharedExpert(rk, &sh_states[r], lw.moe, m_tot, q_pipe);
                    }
                }
            } else {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.submitRoutedMoeOverlapped(rk, &rk.w.layers[l], m_tot, pairs, &sh_states[r]);
                }
            }

            if (w == 1) {
                const rk = self.rankAt(0);
                const lw = &rk.w.layers[l];
                const mhca = abi.Hix2Qwen4MoeHcCombineArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = lw.moe.sh_gate_w.va,
                    .router_wts_va = rk.scratch.rwts.va,
                    .inj_logits_va = rk.scratch.hc_inj.va,
                    .s_io_va = rk.scratch.s.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .top_k = top_k,
                    .hc_count = HC,
                    .inv_hc = inv_hc,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.moe_hc_combine, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhca), null, q_pipe);
            } else {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const lw = &rk.w.layers[l];
                    const mca = abi.Hix2Qwen4MoeCombineArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .routed_outs_va = rk.scratch.r_out.va,
                        .shared_out_va = rk.scratch.sh_out.va,
                        .shared_gate_w_va = lw.moe.sh_gate_w.va,
                        .router_wts_va = rk.scratch.rwts.va,
                        .out_va = rk.scratch.sub_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .top_k = top_k,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.moe_combine, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca), null, q_pipe);
                }
                try self.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tot) * @as(usize, H), self.tp_queues[0..w]);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const mlp_ca = abi.Hix2Qwen4HcCombineArgs{
                        .s_io_va = rk.scratch.s.va,
                        .sublayer_out_va = rk.scratch.sub_out.va,
                        .inj_logits_va = rk.scratch.hc_inj.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .hc_count = HC,
                        .inv_hc = inv_hc,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mlp_ca), null, q_pipe);
                }
            }
        }

        if (n_sample == 0) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
            }
            if (ple_async_active) {
                ple_async_active = false;
                try self.ple_worker.waitDone();
            }
            return;
        }

        // Final hyper-connection mixer on sampled last tokens -> batched vocab-sharded lm_head
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: u32 = rk.w.sh.vocab_local;

            for (0..n_sample) |s_idx| {
                const bi = self.batch_sample_idx[s_idx];
                const last_tok: u64 = @as(u64, self.batch_tok_offs[bi]) + @as(u64, itLastOffset(items[bi].tokens.len));
                const last_s_va: u64 = rk.scratch.s.va + last_tok * @as(u64, HCH) * 2;
                const out_hat_va: u64 = rk.scratch.s_hat.va + @as(u64, s_idx) * @as(u64, HCH) * 2;
                const f_na = abi.Hix2Qwen4HcNormArgs{
                    .x_va = last_s_va,
                    .weight_va = rk.w.final_hc_norm.va,
                    .out_va = out_hat_va,
                    .m_tokens = 1,
                    .hidden_size = H,
                    .hc_count = HC,
                    .eps = mc.rms_norm_eps,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ 1, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, if (s_idx == 0) q_pipe else q_par);
            }

            try self.submitHcDownUp(rk, rk.w.final_hc_down.va, 0, rk.w.final_hc_up.va, rk.scratch.final_h.va, n_sample);

            try self.submitV5Dense(rk, rk.scratch.final_h.va, rk.w.lm_head, rk.scratch.logits.va, n_sample, v_loc, true);
        }

        if (w == 1) {
            const rk = self.rankAt(0);
            const use_two_stage = (vocab_size >= 4096);
            const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
            var any_two_stage = false;

            for (0..n_sample) |s_idx| {
                const bi = self.batch_sample_idx[s_idx];
                const it = items[bi];
                const logits_va_i: u64 = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, vocab_size) * 4;
                const out_tok_va_i: u64 = rk.scratch.out_tok.va + @as(u64, s_idx) * 4;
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
                    try self.device.submitKernelEx(rk.q, rk.k.sample_logits, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sm_args), null, s1_opts);
                    if (active_capture) try tp_entries[0].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
                } else if (use_two_stage) {
                    any_two_stage = true;
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = logits_va_i,
                        .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                        .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                        .vocab_size = vocab_size,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, s1_opts);
                } else {
                    const am_args = abi.Hix2SoftcapArgmaxArgs{
                        .logits_va = logits_va_i,
                        .out_tok_va = out_tok_va_i,
                        .vocab_size = vocab_size,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, s1_opts);
                }
            }
            if (any_two_stage) {
                var first_s2 = true;
                for (0..n_sample) |s_idx| {
                    const bi = self.batch_sample_idx[s_idx];
                    if (items[bi].sampling.temperature > 0.0) continue;
                    const out_tok_va_i: u64 = rk.scratch.out_tok.va + @as(u64, s_idx) * 4;
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                        .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                        .out_tok_va = out_tok_va_i,
                        .out_val_va = 0,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (first_s2) q_pipe else q_par);
                    first_s2 = false;
                }
            }
            if (active_capture) {
                try self.device.endGraphCapture(rk.q);
                tp_capturing[0] = false;
                active_capture = false;
                tp_entries[0].graph.applyPatches(pos_arr[0..items.len], rand_arr[0..items.len]);
                try self.device.replayGraph(rk.q, &tp_entries[0].graph, rk.sig);
                self.graph_captures += 1;
            } else {
                try self.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
        } else if (!any_stochastic) {
            var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);

            for (0..w) |r| {
                const rk = self.rankAt(r);
                const v_loc: u32 = rk.w.sh.vocab_local;
                val_vas[r] = rk.scratch.argmax_tp_val.va;
                idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                out_tok_vas[r] = rk.scratch.out_tok.va;
                vocab_offs[r] = rk.w.sh.vocab_start;
                if (v_loc >= 4096) {
                    const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                    for (0..n_sample) |s_idx| {
                        const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                            .logits_va = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, v_loc) * 4,
                            .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                            .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                            .vocab_size = v_loc,
                            .softcap = mc.final_logit_softcapping,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, if (s_idx == 0) q_pipe else q_par);
                    }
                    for (0..n_sample) |s_idx| {
                        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                            .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                            .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                            .out_tok_va = rk.scratch.argmax_tp_idx.va + @as(u64, s_idx) * 4,
                            .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, s_idx) * 4,
                            .num_parts = n_parts_tp,
                            .pad = 0,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (s_idx == 0) q_pipe else q_par);
                    }
                } else {
                    for (0..n_sample) |s_idx| {
                        const sav = abi.Hix2SoftcapArgmaxValArgs{
                            .logits_va = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, v_loc) * 4,
                            .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, s_idx) * 4,
                            .out_idx_va = rk.scratch.argmax_tp_idx.va + @as(u64, s_idx) * 4,
                            .vocab_size = v_loc,
                            .softcap = mc.final_logit_softcapping,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (s_idx == 0) q_pipe else q_par);
                    }
                }
            }
            if (active_capture) {
                try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], null);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.endGraphCapture(rk.q);
                    tp_capturing[r] = false;
                    tp_entries[r].graph.applyPatches(pos_arr[0..items.len], rand_arr[0..items.len]);
                    try self.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                }
                active_capture = false;
                self.graph_captures += 1;
            } else {
                var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                for (0..w) |r| tp_sigs_val[r] = self.rankAt(r).sig.*;
                try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], tp_sigs_val[0..w]);
            }
        }
        } // end if (!graph_replayed)

        if (w == 1) {
            const rk = self.rankAt(0);
            try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
            if (ple_async_active) {
                ple_async_active = false;
                try self.ple_worker.waitDone();
            }

            try self.device.copyD2H(
                std.mem.sliceAsBytes(self.host_batch_out_toks[0..n_sample]),
                rk.scratch_arena.buf,
                rk.scratch.out_tok.offset,
            );
            for (0..n_sample) |s_idx| {
                out_tokens[self.batch_sample_idx[s_idx]] = self.host_batch_out_toks[s_idx];
            }
        } else if (!any_stochastic) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 65_000_000_000);
                if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
            }
            try self.tp_group.?.checkAbort();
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
        } else {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 65_000_000_000);
                if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
            }
            if (ple_async_active) {
                ple_async_active = false;
                try self.ple_worker.waitDone();
            }
            for (0..n_sample) |s_idx| {
                const bi = self.batch_sample_idx[s_idx];
                const it = items[bi];
                try self.copyOutFullLogits(self.host_tp_logits, s_idx);
                const sp_u = util.sampling.SamplingParams{
                    .max_tokens = it.sampling.max_tokens,
                    .temperature = it.sampling.temperature,
                    .top_p = it.sampling.top_p,
                    .top_k = it.sampling.top_k,
                    .seed = it.sampling.seed,
                };
                const rand_u: f64 = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count);
                out_tokens[bi] = util.sampling.sampleFromLogits(self.host_tp_logits[0..vocab_size], sp_u, mc.final_logit_softcapping, rand_u);
            }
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

    fn freeSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize) void {
        if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(slot_idx));
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| kp.freeSequence(slot_idx);
        }
    }

    fn truncateSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize, pos: usize) void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| kp.truncateSequence(slot_idx, pos);
        }
    }

    fn ensureRangeAllRanks(self: *Qwen4Engine, slot_idx: usize, pos: usize, len: usize) !void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| try kp.ensureRangeAllLayers(slot_idx, pos, len);
        }
    }

    fn freeSnapSlot(self: *Qwen4Engine, ss_idx: u32) void {
        const idx: usize = @intCast(ss_idx);
        if (idx >= self.snaps.len) return;
        if (self.snaps[idx].used) {
            self.snaps[idx].snap.deinit(self.allocator);
            for (self.peer_ranks) |*pr| {
                pr.snaps[idx].deinit(self.allocator);
            }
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
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.radix.*) |*rt| rt.detachSnapshotSlot(@intCast(lru_idx));
        }
        self.freeSnapSlot(@intCast(lru_idx));
        return @intCast(lru_idx);
    }

    fn evictRadixLru(self: *Qwen4Engine, min_blocks_needed: usize) usize {
        if (min_blocks_needed == 0) return 0;
        const rt0 = if (self.radix) |*r| r else return 0;
        const kp0 = if (self.kv_pager) |*k| k else return 0;
        var demoted: usize = 0;
        if (self.kv_offload) |*kvo| {
            demoted = rt0.demoteLruToOffload(kp0, kvo, min_blocks_needed) catch 0;
            if (demoted > 0) self.total_kv_offload_demotions += demoted;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*kvo_r| {
                if (pr.radix) |*rt_r| {
                    if (pr.kv_pager) |*kp_r| {
                        _ = rt_r.demoteLruToOffload(kp_r, kvo_r, min_blocks_needed) catch 0;
                    }
                }
            }
        }
        const rem_needed = min_blocks_needed -| demoted;
        if (rem_needed == 0) return demoted;

        var rel_snaps = std.ArrayList(u32).empty;
        defer rel_snaps.deinit(self.allocator);
        const st_opt0: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| kvo else null;
        const target_free = kp0.freeBlocksRemaining(0) + rem_needed;
        var freed_blocks = rt0.evictLruWithSnapsEx(kp0, st_opt0, rem_needed, &rel_snaps, self.allocator, false);
        while (kp0.freeBlocksRemaining(0) < target_free) {
            const extra = rt0.evictLruWithSnapsEx(kp0, st_opt0, 1, &rel_snaps, self.allocator, true);
            if (extra == 0) break;
            freed_blocks += extra;
        }
        if (freed_blocks > 0) {
            for (self.peer_ranks) |*pr| {
                if (pr.radix) |*rt_r| {
                    if (pr.kv_pager) |*kp_r| {
                        const st_r: ?*KvOffloadMod.KvOffloadStore = if (pr.kv_offload) |*kvo_r| kvo_r else null;
                        var peer_snaps = std.ArrayList(u32).empty;
                        defer peer_snaps.deinit(self.allocator);
                        const t_free_r = kp_r.freeBlocksRemaining(0) + rem_needed;
                        _ = rt_r.evictLruWithSnapsEx(kp_r, st_r, rem_needed, &peer_snaps, self.allocator, false);
                        while (kp_r.freeBlocksRemaining(0) < t_free_r) {
                            const ex_r = rt_r.evictLruWithSnapsEx(kp_r, st_r, 1, &peer_snaps, self.allocator, true);
                            if (ex_r == 0) break;
                        }
                    }
                }
            }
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
            for (0..self.tp_world) |r| {
                const rk = self.rankAt(r);
                if (rk.kv_offload.* == null or rk.kv_pager.* == null or rk.radix.* == null) {
                    can_live_swap = false;
                    break;
                }
                const kvo = &(rk.kv_offload.*.?);
                kvo.pollCompletions();
                if (kvo.freeRamSlots() + kvo.freeDiskSlots() < num_blocks) {
                    can_live_swap = false;
                    break;
                }
            }
        }

        if (can_live_swap) {
            const kp = &(self.kv_pager.?);
            const rt = &(self.radix.?);
            const kvo = &(self.kv_offload.?);

            var snap = try Qwen4PrefixSnapshot.saveFromSlot(self, sl, sl.processed_pos);
            errdefer snap.deinit(self.allocator);

            var swapped_kv = try kvo.offloadSeqToRam(self.allocator, kp, rt.trackedLayers(), sl.slot_idx, num_blocks);
            errdefer kvo.freeSwappedSeq(self.allocator, &swapped_kv);

            var peer_swapped: []KvOffloadMod.SwappedSeq = &.{};
            var peer_snaps: []Qwen4PrefixSnapshot = &.{};
            var peer_snaps_n: usize = 0;
            var peer_kv_n: usize = 0;
            if (self.peer_ranks.len > 0) {
                peer_snaps = try self.allocator.alloc(Qwen4PrefixSnapshot, self.peer_ranks.len);
                errdefer {
                    for (peer_snaps[0..peer_snaps_n]) |*ps| ps.deinit(self.allocator);
                    self.allocator.free(peer_snaps);
                }
                peer_swapped = try self.allocator.alloc(KvOffloadMod.SwappedSeq, self.peer_ranks.len);
                errdefer {
                    for (peer_swapped[0..peer_kv_n], 0..) |*psk, pi| {
                        self.peer_ranks[pi].kv_offload.?.freeSwappedSeq(self.allocator, psk);
                    }
                    self.allocator.free(peer_swapped);
                }
                for (self.peer_ranks, 0..) |*pr, pi| {
                    peer_snaps[pi] = try Qwen4PrefixSnapshot.saveFromArenaSlot(
                        self.allocator,
                        self.device,
                        &pr.w.mc,
                        &pr.state_arena,
                        &pr.slots[sl.slot_idx],
                        sl.processed_pos,
                    );
                    peer_snaps_n = pi + 1;
                    peer_swapped[pi] = try pr.kv_offload.?.offloadSeqToRam(
                        self.allocator,
                        &(pr.kv_pager.?),
                        pr.radix.?.trackedLayers(),
                        sl.slot_idx,
                        num_blocks,
                    );
                    peer_kv_n = pi + 1;
                }
            }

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
                .peer_swapped_kv = peer_swapped,
                .peer_snaps = peer_snaps,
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
        self.freeSequenceAllRanks(sl.slot_idx);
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

        for (self.peer_ranks) |*pr| {
            pr.snaps[ss] = try Qwen4PrefixSnapshot.saveFromArenaSlot(
                self.allocator,
                self.device,
                &pr.w.mc,
                &pr.state_arena,
                &pr.slots[sl.slot_idx],
                sl.processed_pos,
            );
            _ = try pr.radix.?.insertFromSeq(&(pr.kv_pager.?), sl.slot_idx, prefix_toks, ss);
        }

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
                self.freeSequenceAllRanks(sl.slot_idx);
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
                    for (self.peer_ranks, 0..) |*pr, pi| {
                        try pr.kv_offload.?.restoreSeqFromRam(
                            self.allocator,
                            &(pr.kv_pager.?),
                            pr.radix.?.trackedLayers(),
                            pr.q,
                            sl.slot_idx,
                            &sw.peer_swapped_kv[pi],
                        );
                    }
                }
                try sw.snap.restoreToSlot(self, sl);
                sw.snap.deinit(self.allocator);
                for (self.peer_ranks, 0..) |*pr, pi| {
                    if (pi < sw.peer_snaps.len) {
                        try sw.peer_snaps[pi].restoreToArenaSlot(self.device, &pr.state_arena, &pr.slots[sl.slot_idx]);
                        sw.peer_snaps[pi].deinit(self.allocator);
                    }
                }
                if (sw.peer_swapped_kv.len > 0) {
                    self.allocator.free(sw.peer_swapped_kv);
                    sw.peer_swapped_kv = &.{};
                }
                if (sw.peer_snaps.len > 0) {
                    self.allocator.free(sw.peer_snaps);
                    sw.peer_snaps = &.{};
                }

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

                            for (self.peer_ranks) |*pr| {
                                const m_r = if (pr.kv_offload) |*kvo_r|
                                    try pr.radix.?.bindPrefixWithOffload(&(pr.kv_pager.?), kvo_r, pr.q, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], max_blks)
                                else
                                    try pr.radix.?.bindPrefixToSeq(&(pr.kv_pager.?), sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens]);
                                std.debug.assert(m_r.matched_tokens == m_res.matched_tokens and m_r.snapshot_slot == m_res.snapshot_slot);
                            }

                            if (m_res.snapshot_slot) |ss| {
                                if (m_res.snapshot_tokens > 0 and m_res.snapshot_tokens <= probe_len and ss < self.snaps.len and self.snaps[ss].used) {
                                    try self.snaps[ss].snap.restoreToSlot(self, sl);
                                    for (self.peer_ranks) |*pr| {
                                        try pr.snaps[ss].restoreToArenaSlot(self.device, &pr.state_arena, &pr.slots[sl.slot_idx]);
                                    }
                                    self.snap_lru_clock += 1;
                                    self.snaps[ss].last_used_seq = self.snap_lru_clock;
                                    if (m_res.matched_tokens > m_res.snapshot_tokens) {
                                        self.truncateSequenceAllRanks(sl.slot_idx, m_res.snapshot_tokens);
                                    }
                                    start_pos = m_res.snapshot_tokens;
                                    self.total_radix_hits += 1;
                                    self.total_prefill_tokens_saved += start_pos;
                                } else if (m_res.matched_tokens > 0) {
                                    self.freeSequenceAllRanks(sl.slot_idx);
                                }
                            } else if (m_res.matched_tokens > 0) {
                                self.freeSequenceAllRanks(sl.slot_idx);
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
                _ = kp;
                if (!sl.in_use or sl.req_id != c.req_id) continue;
                try self.ensureRangeAllRanks(sl.slot_idx, sl.processed_pos, c.len);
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
                        self.freeSequenceAllRanks(sl.slot_idx);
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
            self.freeSequenceAllRanks(sl.slot_idx);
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
            .tp_world = self.tp_world,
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
            .image_token_id = self.w.mc.image_token_id orelse 248_056,
            .supports_vision = false,
            .vision_max_cells = 0,
            .vision_max_images = 0,
            .has_vcn = false,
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
