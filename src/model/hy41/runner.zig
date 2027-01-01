//! Hy4.1-Flash-INT4 + DFly2.1 `hix2-kir` KernelBundle binder, live `TP=4`/`EP=4`
//! GPU runtime, KV cache (sparse latent + SWA-512 ring + compressed `idx_k`),
//! and rank-0 disk-Engram gather/broadcast dispatcher.
//!
//! Binds all 8 Wave32 `hix2-kir` `.hsaco` modules (38 kernels) via compile-time
//! checked `src/hal/kernel_bundle.zig`.

const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const kb = @import("../../hal/kernel_bundle.zig");
const arena_mod = @import("../../mem/arena.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const ebpf_monitor = @import("../../sched/ebpf_monitor.zig");
const hy_abi = @import("hix2_hy41_abi.zig");
const hy_cfg = @import("config.zig");
const hy_weights = @import("weights.zig");
const hy_loader = @import("loader.zig");
const hy_engram = @import("engram_disk.zig");
const hy_dfly = @import("dfly21.zig");
const hy_steer = @import("steer.zig");
const hy_fitq2 = @import("fitq2.zig");
const fitq_lc = @import("../../loader/fitq_loader_common.zig");
const glp = @import("../../loader/glp.zig");
const glp_runtime = @import("../glp_runtime.zig");

pub const Fp8B128Kernels = struct {
    gemv: hal.KernelDesc,
    gemm: hal.KernelDesc,
    gemm_bm64n64: hal.KernelDesc,
    lmhead: hal.KernelDesc,
};

pub const I4G128Kernels = struct {
    gemv: hal.KernelDesc,
    moe_gate_up_swiglu: hal.KernelDesc,
    moe_down_accum: hal.KernelDesc,
    moe_group_local: hal.KernelDesc,
    moe_gate_up_grouped: hal.KernelDesc,
    moe_down_grouped: hal.KernelDesc,
    moe_down_reduce: hal.KernelDesc,
    moe_router_topk16: hal.KernelDesc,
    i4_quant_x_g128: hal.KernelDesc,
    moe_gate_up_sdot4: hal.KernelDesc,
    moe_down_sdot4: hal.KernelDesc,
};

pub const IhcKernels = struct {
    pre_mix: hal.KernelDesc,
    post_add: hal.KernelDesc,
    rmsnorm_post_add: hal.KernelDesc,
    head_collapse: hal.KernelDesc,
};

pub const MlaKernels = struct {
    mrope_tail64: hal.KernelDesc,
    absorb_q: hal.KernelDesc,
    sparse_attn: hal.KernelDesc,
    sparse_attn_split: ?hal.KernelDesc = null,
    sparse_attn_reduce: ?hal.KernelDesc = null,
    proj_gate: hal.KernelDesc,
    proj_gate_m8: hal.KernelDesc,
    absorb_q_bm64n64: hal.KernelDesc,
    proj_gate_bm64n64: hal.KernelDesc,
    swa_attn_bm8_i8: hal.KernelDesc,
    swa_attn_bm8_i8_split: ?hal.KernelDesc = null,
    swa_prep_q_i8: hal.KernelDesc,
    swa_prep_kv_i8: hal.KernelDesc,
    swa_qk_sdot4: hal.KernelDesc,
    swa_softmax_p8: hal.KernelDesc,
    swa_pv_sdot4: hal.KernelDesc,
    sparse_attn_h8_i8: hal.KernelDesc,
    sparse_attn_h8_i8_split: ?hal.KernelDesc = null,
    dense_prep_q_i8: hal.KernelDesc,
    dense_prep_kv_i8: hal.KernelDesc,
    dense_qk_sdot4: hal.KernelDesc,
    dense_softmax_p8: hal.KernelDesc,
    dense_pv_sdot4: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
};

pub const IndexerKernels = struct {
    pool_gated: hal.KernelDesc,
    score_16h: hal.KernelDesc,
    score_16h_bm16: hal.KernelDesc,
    select_groups: hal.KernelDesc,
};

pub const EngramKernels = struct {
    head_norm_f32: hal.KernelDesc,
    gated_update: hal.KernelDesc,
    bcast4_u4: hal.KernelDesc,
};

pub const Dfly21Kernels = struct {
    fuse012: hal.KernelDesc,
    lc_swiglu_i4: hal.KernelDesc,
    lc_add_logits_i4: hal.KernelDesc,
    lc_add_logits_bf16: hal.KernelDesc,
    confidence: hal.KernelDesc,
    build_indices: hal.KernelDesc,
    pick_top1: hal.KernelDesc,
    fill_causal_indices: hal.KernelDesc,
    fill_grp_pos3d: hal.KernelDesc,
    softmax_stats_f32: hal.KernelDesc,
    sample_cdf_f32: hal.KernelDesc,
    residual_stats_f32: hal.KernelDesc,
    sample_residual_cdf_f32: hal.KernelDesc,
};

pub const DenseKernels = struct {
    bf16_gemv: hal.KernelDesc,
    bf16_gemm: hal.KernelDesc,
    bf16_gemm_bm64n64: hal.KernelDesc,
    embed_gather_bf16: hal.KernelDesc,
    swiglu_plain: hal.KernelDesc,
    add_f16: hal.KernelDesc,
    kv_store: hal.KernelDesc,
    argmax_f32: hal.KernelDesc,
    split_pair_f16: hal.KernelDesc,
    xor80_u8_to_i8: hal.KernelDesc,
    plain8_m8: hal.KernelDesc,
    quant_a8_blk128_fast: hal.KernelDesc,
    unrot_out_fast: hal.KernelDesc,
    moe_unrot_reduce_fast: hal.KernelDesc,
    clamped_swiglu_quant_fast: hal.KernelDesc,
    verify_bytes_m8: hal.KernelDesc,
};

pub const I8GemmKernels = struct {
    quant_x_row: hal.KernelDesc,
    quant_w_bf16_row: hal.KernelDesc,
    quant_w_fp8_b128_row: hal.KernelDesc,
    i8_row_gemm_128x128: hal.KernelDesc,
};

pub const Hy41KernelSet = struct {
    fp8: Fp8B128Kernels,
    i4: I4G128Kernels,
    ihc: IhcKernels,
    mla: MlaKernels,
    indexer: IndexerKernels,
    engram: EngramKernels,
    dfly: Dfly21Kernels,
    dense: DenseKernels,
    i8_gemm: I8GemmKernels,
    fitq2: ?fitq_lc.Fitq2Kernels = null,
    moe_sort: ?hy_fitq2.MoeSortKernels = null,

    pub fn load(
        allocator: std.mem.Allocator,
        io: std.Io,
        dev: u32,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
    ) !Hy41KernelSet {
        const m_fp8 = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_fp8_b128.hsaco");
        const m_i4 = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_i4_g128.hsaco");
        const m_ihc = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_ihc.hsaco");
        const m_mla = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_mla.hsaco");
        const m_idx = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_indexer.hsaco");
        const m_eng = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_engram.hsaco");
        const m_df = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_dfly21.hsaco");
        const m_dn = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_dense.hsaco");
        const m_i8 = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "hy41_i8_gemm.hsaco");

        return .{
            .fp8 = try kb.loadRequired(Fp8B128Kernels, device, m_fp8, .{
                .gemv = "hix2_hy41_fp8_b128_gemv",
                .gemm = "hix2_hy41_fp8_b128_gemm",
                .gemm_bm64n64 = "hix2_hy41_fp8_b128_gemm_bm64n64",
                .lmhead = "hix2_hy41_fp8_b128_lmhead",
            }),
            .i4 = try kb.loadRequired(I4G128Kernels, device, m_i4, .{
                .gemv = "hix2_hy41_i4_g128_gemv",
                .moe_gate_up_swiglu = "hix2_hy41_i4_g128_moe_gate_up_swiglu",
                .moe_down_accum = "hix2_hy41_i4_g128_moe_down_accum",
                .moe_group_local = "hix2_hy41_moe_group_local",
                .moe_gate_up_grouped = "hix2_hy41_i4_g128_moe_gate_up_grouped",
                .moe_down_grouped = "hix2_hy41_i4_g128_moe_down_grouped",
                .moe_down_reduce = "hix2_hy41_i4_g128_moe_down_reduce",
                .moe_router_topk16 = "hix2_hy41_moe_router_topk16",
                .i4_quant_x_g128 = "hix2_hy41_i4_quant_x_g128",
                .moe_gate_up_sdot4 = "hix2_hy41_i4_g128_moe_gate_up_sdot4",
                .moe_down_sdot4 = "hix2_hy41_i4_g128_moe_down_sdot4",
            }),
            .ihc = try kb.loadRequired(IhcKernels, device, m_ihc, .{
                .pre_mix = "hix2_hy41_ihc_pre_mix",
                .post_add = "hix2_hy41_ihc_post_add",
                .rmsnorm_post_add = "hix2_hy41_rmsnorm_ihc_post_add",
                .head_collapse = "hix2_hy41_ihc_head_collapse",
            }),
            .mla = blk: {
                var mk: MlaKernels = .{
                    .mrope_tail64 = undefined,
                    .absorb_q = undefined,
                    .sparse_attn = undefined,
                    .proj_gate = undefined,
                    .proj_gate_m8 = undefined,
                    .absorb_q_bm64n64 = undefined,
                    .proj_gate_bm64n64 = undefined,
                    .swa_attn_bm8_i8 = undefined,
                    .swa_prep_q_i8 = undefined,
                    .swa_prep_kv_i8 = undefined,
                    .swa_qk_sdot4 = undefined,
                    .swa_softmax_p8 = undefined,
                    .swa_pv_sdot4 = undefined,
                    .sparse_attn_h8_i8 = undefined,
                    .dense_prep_q_i8 = undefined,
                    .dense_prep_kv_i8 = undefined,
                    .dense_qk_sdot4 = undefined,
                    .dense_softmax_p8 = undefined,
                    .dense_pv_sdot4 = undefined,
                    .rmsnorm = undefined,
                };
                try kb.loadRequiredInto(&mk, device, m_mla, .{
                    .mrope_tail64 = "hix2_hy41_mrope_interleaved_tail64",
                    .absorb_q = "hix2_hy41_mla_absorb_q",
                    .sparse_attn = "hix2_hy41_mla_sparse_attn",
                    .proj_gate = "hix2_hy41_mla_proj_gate",
                    .proj_gate_m8 = "hix2_hy41_mla_proj_gate_m8",
                    .absorb_q_bm64n64 = "hix2_hy41_mla_absorb_q_bm64n64",
                    .proj_gate_bm64n64 = "hix2_hy41_mla_proj_gate_bm64n64",
                    .swa_attn_bm8_i8 = "hix2_hy41_mla_swa_attn_bm8_i8",
                    .swa_prep_q_i8 = "hix2_hy41_mla_swa_prep_q_i8",
                    .swa_prep_kv_i8 = "hix2_hy41_mla_swa_prep_kv_i8",
                    .swa_qk_sdot4 = "hix2_hy41_mla_swa_qk_sdot4",
                    .swa_softmax_p8 = "hix2_hy41_mla_swa_softmax_p8",
                    .swa_pv_sdot4 = "hix2_hy41_mla_swa_pv_sdot4",
                    .sparse_attn_h8_i8 = "hix2_hy41_mla_sparse_attn_h8_i8",
                    .dense_prep_q_i8 = "hix2_hy41_mla_dense_prep_q_i8",
                    .dense_prep_kv_i8 = "hix2_hy41_mla_dense_prep_kv_i8",
                    .dense_qk_sdot4 = "hix2_hy41_mla_dense_qk_sdot4",
                    .dense_softmax_p8 = "hix2_hy41_mla_dense_softmax_p8",
                    .dense_pv_sdot4 = "hix2_hy41_mla_dense_pv_sdot4",
                    .rmsnorm = "hix2_hy41_rmsnorm",
                });
                try kb.loadOptionalInto(&mk, device, m_mla, .{
                    .sparse_attn_split = "hix2_hy41_mla_sparse_attn_split",
                    .sparse_attn_reduce = "hix2_hy41_mla_sparse_attn_reduce",
                    .swa_attn_bm8_i8_split = "hix2_hy41_mla_swa_attn_bm8_i8_split",
                    .sparse_attn_h8_i8_split = "hix2_hy41_mla_sparse_attn_h8_i8_split",
                }, .allow_missing);
                break :blk mk;
            },
            .indexer = try kb.loadRequired(IndexerKernels, device, m_idx, .{
                .pool_gated = "hix2_hy41_indexer_pool_gated",
                .score_16h = "hix2_hy41_indexer_score_16h",
                .score_16h_bm16 = "hix2_hy41_indexer_score_16h_bm16",
                .select_groups = "hix2_hy41_indexer_select_groups",
            }),
            .engram = try kb.loadRequired(EngramKernels, device, m_eng, .{
                .head_norm_f32 = "hix2_hy41_engram_head_norm_f32",
                .gated_update = "hix2_hy41_engram_gated_update",
                .bcast4_u4 = "hix2_hy41_engram_bcast4_u4",
            }),
            .dfly = try kb.loadRequired(Dfly21Kernels, device, m_df, .{
                .fuse012 = "hix2_hy41_dfly_fuse012",
                .lc_swiglu_i4 = "hix2_hy41_dfly_lc_swiglu_i4",
                .lc_add_logits_i4 = "hix2_hy41_dfly_lc_add_logits_i4",
                .lc_add_logits_bf16 = "hix2_hy41_dfly_lc_add_logits_bf16",
                .confidence = "hix2_hy41_dfly_confidence",
                .build_indices = "hix2_hy41_dfly_build_indices",
                .pick_top1 = "hix2_hy41_dfly_pick_top1",
                .fill_causal_indices = "hix2_hy41_fill_causal_indices",
                .fill_grp_pos3d = "hix2_hy41_fill_grp_pos3d",
                .softmax_stats_f32 = "hix2_hy41_softmax_stats_f32",
                .sample_cdf_f32 = "hix2_hy41_sample_cdf_f32",
                .residual_stats_f32 = "hix2_hy41_residual_stats_f32",
                .sample_residual_cdf_f32 = "hix2_hy41_sample_residual_cdf_f32",
            }),
            .dense = try kb.loadRequired(DenseKernels, device, m_dn, .{
                .bf16_gemv = "hix2_hy41_bf16_gemv",
                .bf16_gemm = "hix2_hy41_bf16_gemm",
                .bf16_gemm_bm64n64 = "hix2_hy41_bf16_gemm_bm64n64",
                .embed_gather_bf16 = "hix2_hy41_embed_gather_bf16",
                .swiglu_plain = "hix2_hy41_swiglu_plain",
                .add_f16 = "hix2_hy41_add_f16",
                .kv_store = "hix2_hy41_kv_store",
                .argmax_f32 = "hix2_hy41_argmax_f32",
                .split_pair_f16 = "hix2_hy41_split_pair_f16",
                .xor80_u8_to_i8 = "hix2_hy41_xor80_u8_to_i8",
                .plain8_m8 = "hix2_hy41_plain8_m8",
                .quant_a8_blk128_fast = "hix2_hy41_quant_a8_blk128_fast",
                .unrot_out_fast = "hix2_hy41_unrot_out_fast",
                .moe_unrot_reduce_fast = "hix2_hy41_moe_unrot_reduce_fast",
                .clamped_swiglu_quant_fast = "hix2_hy41_clamped_swiglu_quant_fast",
                .verify_bytes_m8 = "hix2_hy41_verify_bytes_m8",
            }),
            .i8_gemm = try kb.loadRequired(I8GemmKernels, device, m_i8, .{
                .quant_x_row = "hix2_hy41_quant_x_row",
                .quant_w_bf16_row = "hix2_hy41_quant_w_bf16_row",
                .quant_w_fp8_b128_row = "hix2_hy41_quant_w_fp8_b128_row",
                .i8_row_gemm_128x128 = "hix2_hy41_i8_row_gemm_128x128",
            }),
        };
    }

    pub fn kernelCount() usize {
        var total: usize = 0;
        for (hy_abi.ALL_BUNDLES) |b| total += b.kernels.len;
        return total;
    }
};

pub const LayerStep = enum(u8) {
    engram_inject,
    ihc_attn_pre,
    attn_norm,
    q_kv_proj_and_store,
    compressed_indexer,
    mla_absorbed_attn,
    o_proj_allreduce,
    post_attn_norm,
    ihc_attn_post,
    ihc_mlp_pre,
    mlp_norm,
    dense_ffn,
    latent_moe_ep,
    post_mlp_norm,
    ihc_mlp_post,
};

/// Build the exact ordered operator trace for backbone layer `layer_idx`.
pub fn buildLayerPlan(cfg: *const hy_cfg.Hy41Config, layer_idx: usize, out: []LayerStep) usize {
    var n: usize = 0;
    if (cfg.engramSlotForLayer(layer_idx) != null) {
        out[n] = .engram_inject;
        n += 1;
    }
    out[n] = .ihc_attn_pre;
    n += 1;
    out[n] = .attn_norm;
    n += 1;
    out[n] = .q_kv_proj_and_store;
    n += 1;
    if (cfg.isSparseLayer(layer_idx)) {
        out[n] = .compressed_indexer;
        n += 1;
    }
    out[n] = .mla_absorbed_attn;
    n += 1;
    out[n] = .o_proj_allreduce;
    n += 1;
    if (cfg.sandwich_norm and !cfg.dsa_skip_attn_post_norm) {
        out[n] = .post_attn_norm;
        n += 1;
    }
    out[n] = .ihc_attn_post;
    n += 1;
    out[n] = .ihc_mlp_pre;
    n += 1;
    out[n] = .mlp_norm;
    n += 1;
    out[n] = if (cfg.layer_mlp[layer_idx] == .dense) .dense_ffn else .latent_moe_ep;
    n += 1;
    if (cfg.sandwich_norm) {
        out[n] = .post_mlp_norm;
        n += 1;
    }
    out[n] = .ihc_mlp_post;
    n += 1;
    return n;
}

// ---------------------------------------------------------------------------
// Live TP=4 / EP=4 GPU Runtime
// ---------------------------------------------------------------------------

pub const RuntimeStats = struct {
    engram_hits: u64 = 0,
    engram_misses: u64 = 0,
    engram_bytes_read: u64 = 0,
    engram_stall_ns: u64 = 0,
    engram_bcast_bytes: u64 = 0,
    kfd_evicted_ms_delta: u64 = 0,
    graph_hits: u64 = 0,
    graph_misses: u64 = 0,
};

pub const Hy41SegKey = struct {
    m: u32,
    seg: u16,
    aux: u8 = 0, // flags/rem_pre/save_prenorm
    is_full_ctx: u8 = 0,
};

pub const Hy41PatchKind = enum(u8) {
    slot_base,
    ring_start,
    k_len,
};

pub const Hy41GraphPatch = struct {
    ka_off: u32,
    kind: Hy41PatchKind,
};

const HY41_GRAPH_CAP: usize = 1024;
const Hy41GraphCache = aql_graph.AqlGraphCache(Hy41SegKey, HY41_GRAPH_CAP, 16 * 1024);

fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

fn i4QuantBytes(m_rows: usize, k_in: usize) usize {
    const n_words = (k_in + 7) >> 3;
    const n_groups = (k_in + 127) >> 7;
    return align256(m_rows * n_words * 8) + align256(m_rows * n_groups * 4) + align256(m_rows * n_groups * 4);
}

fn i4QuantBytesG64(m_rows: usize, k_in: usize) usize {
    const n_words = (k_in + 7) >> 3;
    const n_g64 = (k_in + 63) >> 6;
    return align256(m_rows * n_words * 8) + align256(m_rows * n_g64 * 4) + align256(m_rows * n_g64 * 4);
}

pub const RankCtx = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: hal.Signal,
    kernels: Hy41KernelSet,
    weights: hy_weights.Hy41Weights,
    kv_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,

    // Per-layer KV cache & optional INT8 per-row FP16 scales (DFly2.1 = 0 extra!).
    kv_va: [hy_cfg.MAX_LAYERS]u64 = @splat(0),
    kv_scale_va: [hy_cfg.MAX_LAYERS]u64 = @splat(0),
    kv_ring_cap: [hy_cfg.MAX_LAYERS]u32 = @splat(0),
    idx_k: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,
    idx_recent: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,
    idx_tail: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,

    // Shared scratch buffers sized for `max_batch`.
    tok_ids: arena_mod.VramSlice = undefined,
    pos3d: arena_mod.VramSlice = undefined,
    inv_freq_sparse: arena_mod.VramSlice = undefined,
    inv_freq_swa: arena_mod.VramSlice = undefined,
    streams: arena_mod.VramSlice = undefined,
    streams_alt: arena_mod.VramSlice = undefined,
    streams_parity: u1 = 0,
    post_w: arena_mod.VramSlice = undefined,
    h: arena_mod.VramSlice = undefined,
    h_norm: arena_mod.VramSlice = undefined,
    prenorm_h: arena_mod.VramSlice = undefined,
    q_lora: arena_mod.VramSlice = undefined,
    q_lora_norm: arena_mod.VramSlice = undefined,
    q_full: arena_mod.VramSlice = undefined,
    q_nope: arena_mod.VramSlice = undefined,
    q_rope: arena_mod.VramSlice = undefined,
    q_abs: arena_mod.VramSlice = undefined,
    kv_a_raw: arena_mod.VramSlice = undefined,
    kv_lat: arena_mod.VramSlice = undefined,
    k_rope: arena_mod.VramSlice = undefined,
    attn_gate: arena_mod.VramSlice = undefined,
    attn_read: arena_mod.VramSlice = undefined,
    attn_out: arena_mod.VramSlice = undefined,
    mla_split_buf: arena_mod.VramSlice = undefined,
    proj_out: arena_mod.VramSlice = undefined,
    proj_norm: arena_mod.VramSlice = undefined,
    dense_g: arena_mod.VramSlice = undefined,
    dense_u: arena_mod.VramSlice = undefined,
    dense_act: arena_mod.VramSlice = undefined,
    moe_lat: arena_mod.VramSlice = undefined,
    router_logits_f32: arena_mod.VramSlice = undefined,
    topk_idx: arena_mod.VramSlice = undefined,
    topk_w: arena_mod.VramSlice = undefined,
    moe_gu: arena_mod.VramSlice = undefined,
    moe_xq: arena_mod.VramSlice = undefined,
    moe_guq: arena_mod.VramSlice = undefined,
    i8_xq: arena_mod.VramSlice = undefined,
    i8_wq: arena_mod.VramSlice = undefined,
    i8_xq_va: u64 = 0,
    i8_xq_m: u32 = 0,
    i8_xq_k: u32 = 0,
    i8_xq_flags: u32 = 0,
    fitq2_proj_scratch: hy_fitq2.ProjScratch = undefined,
    fitq2_moe_scratch: hy_fitq2.MoeScratch = undefined,
    fitq2_twopass_scratch: arena_mod.VramSlice = undefined,
    moe_group_meta: arena_mod.VramSlice = undefined,
    moe_down_slot_f32: arena_mod.VramSlice = undefined,
    moe_down_f32: arena_mod.VramSlice = undefined,
    moe_out: arena_mod.VramSlice = undefined,
    graph_cache: Hy41GraphCache = .{},
    graph_patches: [HY41_GRAPH_CAP][8]Hy41GraphPatch = @splat(@splat(.{ .ka_off = 0, .kind = .slot_base })),
    graph_patch_lens: [HY41_GRAPH_CAP]u8 = @splat(0),
    active_graph: ?*aql_graph.AqlGraph = null,
    active_graph_slot: usize = 0,
    sh_g: arena_mod.VramSlice = undefined,
    sh_u: arena_mod.VramSlice = undefined,
    sh_act: arena_mod.VramSlice = undefined,
    sh_out: arena_mod.VramSlice = undefined,
    indices_i32: arena_mod.VramSlice = undefined,
    logits_f32: arena_mod.VramSlice = undefined,
    argmax_v: arena_mod.VramSlice = undefined,
    argmax_i: arena_mod.VramSlice = undefined,
    sample_stats: arena_mod.VramSlice = undefined,
    sample_draft_toks: arena_mod.VramSlice = undefined,
    sample_out_tok: arena_mod.VramSlice = undefined,
    sample_logit_out: arena_mod.VramSlice = undefined,
    dfly_draft_logits_f32: arena_mod.VramSlice = undefined,
    eng_rows: [hy_cfg.MAX_ENGRAM_LAYERS]arena_mod.VramSlice = undefined,
    eng_hashes: [hy_cfg.MAX_ENGRAM_LAYERS]arena_mod.VramSlice = undefined,
    eng_normed: arena_mod.VramSlice = undefined,
    eng_proj: arena_mod.VramSlice = undefined,
    idx_q: arena_mod.VramSlice = undefined,
    idx_tk: arena_mod.VramSlice = undefined,
    idx_head_w: arena_mod.VramSlice = undefined,
    idx_scores: arena_mod.VramSlice = undefined,
    idx_grp_pos3d: [hy_cfg.MAX_LAYERS]arena_mod.VramSlice = undefined,
    last_prenorm_h: arena_mod.VramSlice = undefined,
    dfly_target_topk: [hy_cfg.MAX_DFLY_LAYERS]arena_mod.VramSlice = undefined,
    dfly_blocks: arena_mod.VramSlice = undefined,
    dfly_eh_in: arena_mod.VramSlice = undefined,
    dfly_fused: arena_mod.VramSlice = undefined,
    dfly_indices_i32: [hy_cfg.MAX_DFLY_LAYERS]arena_mod.VramSlice = undefined,
    dfly_prev_tok: arena_mod.VramSlice = undefined,
    dfly_prev_emb: arena_mod.VramSlice = undefined,
    dfly_lc_he: arena_mod.VramSlice = undefined,
    dfly_lc_h: arena_mod.VramSlice = undefined,
    dfly_lc_e: arena_mod.VramSlice = undefined,
    dfly_lc_mid: arena_mod.VramSlice = undefined,
    dfly_lc_low: arena_mod.VramSlice = undefined,
    dfly_mlp_g: arena_mod.VramSlice = undefined,
    dfly_mlp_u: arena_mod.VramSlice = undefined,
    dfly_mlp_act: arena_mod.VramSlice = undefined,
    dfly_top1_pair: arena_mod.VramSlice = undefined,
    dfly_top1_gathered: arena_mod.VramSlice = undefined,
    dfly_draft_tokens: arena_mod.VramSlice = undefined,
    dfly_draft_vals: arena_mod.VramSlice = undefined,
    dfly_argmax_v: arena_mod.VramSlice = undefined,
    dfly_argmax_i: arena_mod.VramSlice = undefined,
    dfly_conf_logit: arena_mod.VramSlice = undefined,
};

fn buildInvFreq(allocator: std.mem.Allocator, rope_dim: u32, theta: f32) ![]f32 {
    const half = rope_dim / 2;
    const out = try allocator.alloc(f32, half);
    for (0..half) |i| {
        const exp: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(rope_dim));
        out[i] = 1.0 / std.math.pow(f32, theta, exp);
    }
    return out;
}

pub const Hy41Runtime = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    tp_group: p2p_tp.TpGroup,
    cfg: hy_cfg.Hy41Config,
    max_seq_len: u32,
    max_batch: u32,
    kv_i8: bool,
    is_fitq2: bool = false,
    prof_enabled: bool = false,
    prof_level: u8 = 0,
    prof_xray_calls: u64 = 0,
    prof_ts_l10: [24]?hal.Signal = @splat(null),
    prof_ts_l13: [24]?hal.Signal = @splat(null),
    prof_ts_dfly: [8]?hal.Signal = @splat(null),
    prof_fwd_calls: u64 = 0,
    prof_draft_calls: u64 = 0,
    prof_fwd_m: u32 = 0,
    prof_ns_engram: u64 = 0,
    prof_ns_attn_comp: u64 = 0,
    prof_ns_attn_ar: u64 = 0,
    prof_ns_mlp_dense: u64 = 0,
    prof_ns_moe_routed: u64 = 0,
    prof_ns_mlp_ar: u64 = 0,
    prof_ns_head: u64 = 0,
    prof_ns_dr_embed: u64 = 0,
    prof_ns_dr_topk: u64 = 0,
    prof_ns_dr_layers: u64 = 0,
    prof_ns_dr_head: u64 = 0,
    prof_ns_dr_lc: u64 = 0,
    ranks: []RankCtx,
    stats: RuntimeStats = .{},
    kfd_evicted_start_ms: u64 = 0,
    // Host staging buffers for disk-Engram pipelined gather, index list, and DFly2.1.
    eng_buckets_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]i32,
    eng_rows_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]u8,
    eng_rows_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null),
    eng_hashes_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null),
    eng_bcast_sig: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.Signal = @splat(null),
    eng_bcast_peer_ok: bool = false,
    eng_mu: std.Io.Mutex = .init,
    eng_cv: std.Io.Condition = .init,
    eng_thread: ?std.Thread = null,
    eng_stop: bool = false,
    eng_job_gen: u64 = 0,
    eng_job_started_gen: u64 = 0,
    eng_slot_done: [hy_cfg.MAX_ENGRAM_LAYERS]u64 = @splat(0),
    eng_slot_err: [hy_cfg.MAX_ENGRAM_LAYERS]?anyerror = @splat(null),
    eng_slot_hits: [hy_cfg.MAX_ENGRAM_LAYERS]u64 = @splat(0),
    eng_slot_misses: [hy_cfg.MAX_ENGRAM_LAYERS]u64 = @splat(0),
    eng_job_tokens: []const u32 = &.{},
    eng_job_history: []const u32 = &.{},
    eng_job_pos_base: u32 = 0,
    eng_job_active: bool = false,
    idx_host: []i32,
    pos3d_host: []i32,
    idx_grp_pos3d_host: []i32,
    dfly_idx_host: []i32,
    dfly_topk_row_host: []i32,
    last_target_k_len: [hy_cfg.MAX_DFLY_LAYERS]u32 = @splat(0),
    last_target_idx_stride: [hy_cfg.MAX_DFLY_LAYERS]u32 = @splat(0),
    last_target_row: u32 = 0,
    ar_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    ar_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    ar_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    ar_sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    steer: ?hy_steer.Hy41SteerRuntime = null,

    pub const KV_ARENA_SLACK_BYTES: usize = 64 * 1024 * 1024;
    pub const WEIGHT_ARENA_SLACK_BYTES: usize = 256 * 1024 * 1024;
    pub const BASE_HEADROOM_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    /// Exact per-rank scratch arena sizing used by `Hy41Runtime.init`.
    pub fn estimateScratchBytes(
        cfg: *const hy_cfg.Hy41Config,
        tp_world: u32,
        max_seq_len: u32,
        max_batch: u32,
    ) usize {
        return estimateScratchBytesEx(cfg, tp_world, max_seq_len, max_batch, false);
    }

    pub fn estimateScratchBytesEx(
        cfg: *const hy_cfg.Hy41Config,
        tp_world: u32,
        max_seq_len: u32,
        max_batch: u32,
        is_fitq2: bool,
    ) usize {
        const sparse_n: usize = cfg.sparseLayerCount();
        const max_h_local: usize = cfg.swa_num_heads / tp_world;
        const mb: usize = max_batch;
        const H: usize = cfg.hidden_size;
        const eng_cols: usize = @as(usize, cfg.engram_max_ngram_size - 1) * cfg.engram_n_head_per_ngram;
        const eng_row_b: usize = @intCast(cfg.engramRowBytes());
        const dfly_key_cap: usize = cfg.dfly.keyListCapacity();
        return mb * 64 * 1024 + // ids/pos/misc
            mb * cfg.hc_mult * H * 4 + // streams + alt
            mb * H * 36 + // h/norm/proj/moe/shared/last_prenorm_h
            mb * max_h_local * (cfg.qkHeadDim() * 6 + cfg.kv_lora_rank * 4 + cfg.v_head_dim * 4) +
            1024 * (2 + 512) * 4 + // mla_split_buf (decode/verify split-K partials, hm * n_splits <= 1024)
            mb * cfg.dense_intermediate_size / tp_world * 8 +
            @max(mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 2, @as(usize, 168 * 1024 * 1024)) + mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 2 +
            i4QuantBytes(mb, cfg.routed_expert_hidden_size) +
            i4QuantBytesG64(mb * cfg.num_experts_per_tok, cfg.moe_intermediate_size) +
            align256(mb * 4096) + align256(mb * 4) +
            align256(4096 * 4096) + align256(4096 * 4) +
            (2 * cfg.n_routed_experts + mb * cfg.num_experts_per_tok) * 4 +
            mb * cfg.num_experts_per_tok * cfg.routed_expert_hidden_size * 4 +
            mb * cfg.n_routed_experts * 4 +
            mb * cfg.candidate_topk * 4 +
            @min(mb, hy_dfly.MAX_BLOCK_SIZE) * cfg.vocab_size * 4 + // logits_f32 (only decode/verify block rows)
            hy_dfly.MAX_SPEC_TOKENS * ((cfg.vocab_size + tp_world - 1) / tp_world) * 4 + 4096 + // dfly_draft_logits_f32
            mb * eng_cols * eng_row_b * 8 +
            mb * cfg.index_n_heads * cfg.index_head_dim * 4 +
            sparse_n * (mb + cfg.compress_ratio) * cfg.index_head_dim * 2 +
            mb * ((max_seq_len + cfg.compress_ratio - 1) / cfg.compress_ratio) * 4 +
            sparse_n * 3 * ((mb + cfg.compress_ratio - 1) / cfg.compress_ratio + 1) * 4 +
            hy_cfg.MAX_DFLY_LAYERS * mb * cfg.candidate_topk * 4 +
            hy_cfg.MAX_DFLY_LAYERS * hy_dfly.MAX_SPEC_TOKENS * dfly_key_cap * 4 +
            (if (is_fitq2) hy_fitq2.estimateDenseScratchBytes(max_batch, @max(cfg.hidden_size, cfg.swa_num_heads / tp_world * cfg.v_head_dim)) + hy_fitq2.MoeScratch.estimateBytes(max_batch, cfg.num_experts_per_tok, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size) + 32 * 1024 * 1024 + 288 * 1024 * 1024 else @as(usize, 0)) +
            96 * 1024 * 1024;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        gpu_ids: []const u32,
        model_dir: []const u8,
        max_seq_len: u32,
        max_batch: u32,
        kv_i8: bool,
        load_dfly: bool,
        engram_cache_rows: usize,
        out_log: anytype,
    ) !*Hy41Runtime {
        const tp_world: u32 = @intCast(gpu_ids.len);
        var manifest = try hy_loader.Hy41Manifest.open(allocator, model_dir);
        defer manifest.deinit();
        const cfg = manifest.config;
        try out_log.print(
            "[hy41] manifest OK: layers={d} sparse={d} engram_shards={d} ({d:.2} GiB disk, 0 GiB VRAM) dfly21={}\n",
            .{
                cfg.num_hidden_layers,
                cfg.sparseLayerCount(),
                manifest.num_engram_shards,
                @as(f64, @floatFromInt(manifest.totalEngramDiskBytes())) / (1024.0 * 1024.0 * 1024.0),
                manifest.has_dfly21,
            },
        );

        const max_p2p_bytes = @as(usize, max_batch) * cfg.hc_mult * cfg.hidden_size * 4;
        var tp_group = try p2p_tp.TpGroup.initWithOpts(
            allocator,
            io,
            device,
            hsaco_dir,
            topo,
            mem_kind,
            gpu_ids,
            max_p2p_bytes,
            .{
                .autotune = .{
                    .prefill_elems = @as(usize, max_batch) * cfg.hidden_size,
                    .decode_elems = 8 * cfg.hidden_size,
                },
            },
        );
        // Keep Hy4.1 FP16 async collectives strictly on exact lossless paths (no legacy 6-bit TI8).
        tp_group.use_ti8 = false;
        errdefer tp_group.deinit();

        const ranks = try allocator.alloc(RankCtx, tp_world);
        var init_count: usize = 0;
        errdefer {
            for (ranks[0..init_count]) |*rc| {
                rc.scratch_arena.deinit(device);
                rc.kv_arena.deinit(device);
                rc.weights.deinit();
                device.freeSignal(rc.dev_idx, rc.sig);
                device.destroyQueue(rc.q);
            }
            allocator.free(ranks);
        }

        const inv_sp = try buildInvFreq(allocator, cfg.qk_rope_head_dim, cfg.sparse_rope_theta);
        defer allocator.free(inv_sp);
        const inv_sw = try buildInvFreq(allocator, cfg.qk_rope_head_dim, cfg.swa_rope_theta);
        defer allocator.free(inv_sw);

        const swa_ring_cap: u32 = cfg.sliding_window + max_batch;
        const kv_elem: usize = if (kv_i8) 1 else 2;
        const kv_stride: usize = cfg.kvCacheDim();
        const sparse_n: usize = cfg.sparseLayerCount();
        const swa_n: usize = cfg.num_hidden_layers - sparse_n;
        const kv_scale_bytes_total: usize = if (kv_i8)
            (sparse_n * @as(usize, max_seq_len) + swa_n * @as(usize, swa_ring_cap)) * 2
        else
            0;
        const kv_total_bytes: usize =
            sparse_n * @as(usize, max_seq_len) * kv_stride * kv_elem +
            swa_n * @as(usize, swa_ring_cap) * kv_stride * kv_elem +
            sparse_n * ((@as(usize, max_seq_len) + cfg.compress_ratio - 1) / cfg.compress_ratio) * cfg.index_head_dim * 2 +
            kv_scale_bytes_total +
            KV_ARENA_SLACK_BYTES;

        const max_h_local: usize = cfg.swa_num_heads / tp_world;
        const mb: usize = max_batch;
        const H: usize = cfg.hidden_size;
        const eng_cols: usize = @as(usize, cfg.engram_max_ngram_size - 1) * cfg.engram_n_head_per_ngram;
        const eng_row_b: usize = @intCast(cfg.engramRowBytes());
        const dfly_key_cap: usize = cfg.dfly.keyListCapacity();
        const scratch_bytes: usize = estimateScratchBytesEx(&cfg, tp_world, max_seq_len, max_batch, manifest.is_fitq2);

        for (0..tp_world) |ri| {
            const dev_i: u32 = @intCast(ri);
            const plan = try hy_weights.TpEpShardPlan.init(&cfg, tp_world, @intCast(ri), tp_world, @intCast(ri));
            const q = try device.createQueue(dev_i, .high);
            errdefer device.destroyQueue(q);
            const sig = try device.allocSignal(dev_i);
            errdefer device.freeSignal(dev_i, sig);
            var kernels = try Hy41KernelSet.load(allocator, io, dev_i, device, hsaco_dir);
            if (manifest.is_fitq2) {
                kernels.fitq2 = try fitq_lc.Fitq2Kernels.load(allocator, io, device, dev_i, hsaco_dir);
                const m_qmoe = try device.loadHsacoFile(allocator, io, dev_i, hsaco_dir, "qwen4_moe.hsaco");
                kernels.moe_sort = try kb.loadRequired(hy_fitq2.MoeSortKernels, device, m_qmoe, .{
                    .sort_hist = "hix2_qwen4_moe_sort_hist",
                    .sort_scatter = "hix2_qwen4_moe_sort_scatter",
                    .group_small_m = "hix2_qwen4_moe_group_small_m",
                });
            }
            try out_log.print("[hy41] rank {d}/{d} (gpu {d}): uploading weights (EP={d} experts [{d}..{d}))...\n", .{
                ri, tp_world, gpu_ids[ri], tp_world, plan.local_expert_start, plan.local_expert_start + plan.local_expert_count,
            });
            var weights = try hy_weights.Hy41Weights.loadFromManifest(
                allocator,
                device,
                dev_i,
                mem_kind,
                &manifest,
                plan,
                load_dfly,
                engram_cache_rows,
                0,
            );
            errdefer weights.deinit();
            try out_log.print("[hy41] rank {d}: uploaded {d:.2} GiB VRAM (0 GiB Engram)\n", .{
                ri, @as(f64, @floatFromInt(weights.uploaded_bytes)) / (1024.0 * 1024.0 * 1024.0),
            });

            var kv_arena = try arena_mod.VramArena.init(device, dev_i, kv_total_bytes, mem_kind);
            errdefer kv_arena.deinit(device);
            var scratch_arena = try arena_mod.VramArena.init(device, dev_i, scratch_bytes, mem_kind);
            errdefer scratch_arena.deinit(device);

            var rc = RankCtx{
                .dev_idx = dev_i,
                .q = q,
                .sig = sig,
                .kernels = kernels,
                .weights = weights,
                .kv_arena = kv_arena,
                .scratch_arena = scratch_arena,
            };

            // Allocate KV caches per layer (0 extra for DFly2.1!).
            for (0..cfg.num_hidden_layers) |li| {
                const is_sp = cfg.isSparseLayer(li);
                const cap: u32 = if (is_sp) max_seq_len else swa_ring_cap;
                rc.kv_ring_cap[li] = if (is_sp) 0 else swa_ring_cap;
                rc.kv_va[li] = (try rc.kv_arena.alloc(@as(usize, cap) * kv_stride * kv_elem, 256)).va;
                if (kv_i8) {
                    rc.kv_scale_va[li] = (try rc.kv_arena.alloc(@as(usize, cap) * 2, 256)).va;
                }
                if (is_sp) {
                    const n_grp: usize = (@as(usize, max_seq_len) + cfg.compress_ratio - 1) / cfg.compress_ratio;
                    rc.idx_k[li] = try rc.kv_arena.alloc(n_grp * cfg.index_head_dim * 2, 256);
                }
            }

            // Allocate scratch slices.
            rc.tok_ids = try rc.scratch_arena.alloc(mb * 4, 256);
            rc.pos3d = try rc.scratch_arena.alloc(3 * mb * 4, 256);
            rc.inv_freq_sparse = try rc.scratch_arena.allocUpload(device, std.mem.sliceAsBytes(inv_sp), 256);
            rc.inv_freq_swa = try rc.scratch_arena.allocUpload(device, std.mem.sliceAsBytes(inv_sw), 256);
            rc.streams = try rc.scratch_arena.alloc(mb * cfg.hc_mult * H * 2, 256);
            rc.streams_alt = try rc.scratch_arena.alloc(mb * cfg.hc_mult * H * 2, 256);
            rc.post_w = try rc.scratch_arena.alloc(mb * cfg.hc_mult * 4, 256);
            rc.h = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.h_norm = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.prenorm_h = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.q_lora = try rc.scratch_arena.alloc(mb * cfg.q_lora_rank * 2, 256);
            rc.q_lora_norm = try rc.scratch_arena.alloc(mb * cfg.q_lora_rank * 2, 256);
            rc.q_full = try rc.scratch_arena.alloc(mb * max_h_local * cfg.qkHeadDim() * 2, 256);
            rc.q_nope = try rc.scratch_arena.alloc(mb * max_h_local * cfg.qk_nope_head_dim * 2, 256);
            rc.q_rope = try rc.scratch_arena.alloc(mb * max_h_local * cfg.qk_rope_head_dim * 2, 256);
            rc.q_abs = try rc.scratch_arena.alloc(mb * max_h_local * cfg.kv_lora_rank * 2, 256);
            rc.kv_a_raw = try rc.scratch_arena.alloc(mb * kv_stride * 2, 256);
            rc.kv_lat = try rc.scratch_arena.alloc(mb * cfg.kv_lora_rank * 2, 256);
            rc.k_rope = try rc.scratch_arena.alloc(mb * cfg.qk_rope_head_dim * 2, 256);
            rc.attn_gate = try rc.scratch_arena.alloc(mb * max_h_local * cfg.v_head_dim * 2, 256);
            rc.attn_read = try rc.scratch_arena.alloc(mb * max_h_local * cfg.kv_lora_rank * 2, 256);
            rc.attn_out = try rc.scratch_arena.alloc(mb * max_h_local * cfg.v_head_dim * 2, 256);
            rc.mla_split_buf = try rc.scratch_arena.alloc(1024 * (2 + 512) * 4, 256);
            rc.proj_out = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.proj_norm = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.dense_g = try rc.scratch_arena.alloc(mb * plan.local_dense_inter * 2, 256);
            rc.dense_u = try rc.scratch_arena.alloc(mb * plan.local_dense_inter * 2, 256);
            rc.dense_act = try rc.scratch_arena.alloc(mb * plan.local_dense_inter * 2, 256);
            rc.moe_lat = try rc.scratch_arena.alloc(mb * cfg.routed_expert_hidden_size * 2, 256);
            rc.router_logits_f32 = try rc.scratch_arena.alloc(mb * cfg.n_routed_experts * 4, 256);
            rc.topk_idx = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * 4, 256);
            rc.topk_w = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * 4, 256);
            rc.moe_gu = try rc.scratch_arena.alloc(@max(mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 2, @as(usize, 168 * 1024 * 1024)), 256);
            rc.moe_xq = try rc.scratch_arena.alloc(i4QuantBytes(mb, cfg.routed_expert_hidden_size), 256);
            rc.moe_guq = try rc.scratch_arena.alloc(i4QuantBytesG64(mb * cfg.num_experts_per_tok, cfg.moe_intermediate_size), 256);
            rc.i8_xq = try rc.scratch_arena.alloc(align256(mb * 4096) + align256(mb * 4), 256);
            rc.i8_wq = try rc.scratch_arena.alloc(align256(4096 * 4096) + align256(4096 * 4), 256);
            if (manifest.is_fitq2) {
                const max_fitq2_k: u32 = @max(cfg.hidden_size, @max(cfg.swa_num_heads / tp_world * cfg.v_head_dim, plan.local_dense_inter));
                rc.fitq2_proj_scratch = try hy_fitq2.ProjScratch.alloc(&rc.scratch_arena, max_batch, max_fitq2_k);
                rc.fitq2_moe_scratch = try hy_fitq2.MoeScratch.alloc(&rc.scratch_arena, max_batch, cfg.num_experts_per_tok, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size);
                rc.fitq2_twopass_scratch = try rc.scratch_arena.alloc(32 * 1024 * 1024, 256);
                if (rc.weights.fitq2) |*f2| {
                    hy_fitq2.attachFastProjectionScratch(f2, rc.fitq2_twopass_scratch.va, rc.fitq2_twopass_scratch.size, tp_world);
                    const n_exp = try hy_fitq2.expandDensePacked(device, rc.q, &rc.sig, &rc.scratch_arena, &rc.kernels.fitq2.?, f2);
                    std.debug.print("[hy41-fitq2] rank={d} expanded_dense={d}\n", .{ ri, n_exp });
                }
            }
            rc.moe_group_meta = try rc.scratch_arena.alloc((2 * cfg.n_routed_experts + mb * cfg.num_experts_per_tok) * 4, 256);
            rc.moe_down_slot_f32 = try rc.scratch_arena.alloc(mb * cfg.num_experts_per_tok * cfg.routed_expert_hidden_size * 4, 256);
            rc.moe_down_f32 = try rc.scratch_arena.alloc(mb * cfg.routed_expert_hidden_size * 4, 256);
            rc.moe_out = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.sh_g = try rc.scratch_arena.alloc(mb * plan.local_shared_inter * 2, 256);
            rc.sh_u = try rc.scratch_arena.alloc(mb * plan.local_shared_inter * 2, 256);
            rc.sh_act = try rc.scratch_arena.alloc(mb * plan.local_shared_inter * 2, 256);
            rc.sh_out = try rc.scratch_arena.alloc(mb * H * 2, 256);
            rc.indices_i32 = try rc.scratch_arena.alloc(mb * cfg.candidate_topk * 4, 256);
            rc.logits_f32 = try rc.scratch_arena.alloc(@min(mb, hy_dfly.MAX_BLOCK_SIZE) * cfg.vocab_size * 4, 256);
            rc.argmax_v = try rc.scratch_arena.alloc(mb * 4, 256);
            rc.argmax_i = try rc.scratch_arena.alloc(mb * 4, 256);
            rc.sample_stats = try rc.scratch_arena.alloc(hy_dfly.MAX_BLOCK_SIZE * 4 * @sizeOf(f32), 64);
            rc.sample_draft_toks = try rc.scratch_arena.alloc(hy_dfly.MAX_BLOCK_SIZE * @sizeOf(u32), 64);
            rc.sample_out_tok = try rc.scratch_arena.alloc(@sizeOf(u32), 64);
            rc.sample_logit_out = try rc.scratch_arena.alloc(@sizeOf(f32), 64);
            rc.dfly_draft_logits_f32 = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * plan.local_vocab_count * @sizeOf(f32), 256);
            for (0..cfg.num_engram_layers) |es| {
                rc.eng_rows[es] = try rc.scratch_arena.alloc(mb * eng_cols * eng_row_b, 256);
                rc.eng_hashes[es] = try rc.scratch_arena.alloc(mb * eng_cols * 4, 256);
            }
            rc.eng_normed = try rc.scratch_arena.alloc(mb * eng_cols * cfg.engramHeadDim() * 2, 256);
            rc.eng_proj = try rc.scratch_arena.alloc(mb * (cfg.hc_mult + 1) * H * 2, 256);
            rc.idx_q = try rc.scratch_arena.alloc(mb * cfg.index_n_heads * cfg.index_head_dim * 2, 256);
            rc.idx_tk = try rc.scratch_arena.alloc(mb * cfg.index_head_dim * 2, 256);
            rc.idx_head_w = try rc.scratch_arena.alloc(mb * cfg.index_n_heads * 2, 256);
            rc.idx_scores = try rc.scratch_arena.alloc(mb * ((@as(usize, max_seq_len) + cfg.compress_ratio - 1) / cfg.compress_ratio) * 4, 256);
            for (0..cfg.num_hidden_layers) |li| {
                if (cfg.isSparseLayer(li)) {
                    rc.idx_grp_pos3d[li] = try rc.scratch_arena.alloc(3 * ((mb + cfg.compress_ratio - 1) / cfg.compress_ratio + 1) * 4, 256);
                    rc.idx_recent[li] = try rc.scratch_arena.alloc((mb + cfg.compress_ratio) * cfg.index_head_dim * 2, 256);
                    rc.idx_tail[li] = try rc.scratch_arena.alloc(cfg.compress_ratio * cfg.index_head_dim * 2, 256);
                }
            }
            rc.last_prenorm_h = try rc.scratch_arena.alloc(mb * H * 2, 256);
            for (0..cfg.dfly.num_hidden_layers) |dl| {
                rc.dfly_target_topk[dl] = try rc.scratch_arena.alloc(mb * cfg.candidate_topk * 4, 256);
            }
            rc.dfly_blocks = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * H * 2, 256);
            rc.dfly_eh_in = try rc.scratch_arena.alloc(2 * H * 2, 256);
            rc.dfly_fused = try rc.scratch_arena.alloc(H * 2, 256);
            for (0..cfg.dfly.num_hidden_layers) |dl| {
                rc.dfly_indices_i32[dl] = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * dfly_key_cap * 4, 256);
            }
            rc.dfly_prev_tok = try rc.scratch_arena.alloc(4, 256);
            rc.dfly_prev_emb = try rc.scratch_arena.alloc(H * 2, 256);
            rc.dfly_lc_he = try rc.scratch_arena.alloc(2 * H * 2, 256);
            rc.dfly_lc_h = .{ .offset = rc.dfly_lc_he.offset, .va = rc.dfly_lc_he.va, .size = H * 2 };
            rc.dfly_lc_e = .{ .offset = rc.dfly_lc_he.offset + H * 2, .va = rc.dfly_lc_he.va + H * 2, .size = H * 2 };
            rc.dfly_lc_mid = try rc.scratch_arena.alloc(cfg.dfly.logit_correction_intermediate_size * 2, 256);
            rc.dfly_lc_low = try rc.scratch_arena.alloc(cfg.dfly.logit_correction_rank * 2, 256);
            const dfly_gu_elems: usize = @max(@as(usize, hy_dfly.MAX_SPEC_TOKENS) * plan.local_dfly_inter, @as(usize, cfg.dfly.logit_correction_intermediate_size));
            rc.dfly_mlp_g = try rc.scratch_arena.alloc(dfly_gu_elems * 2, 256);
            rc.dfly_mlp_u = try rc.scratch_arena.alloc(dfly_gu_elems * 2, 256);
            rc.dfly_mlp_act = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * plan.local_dfly_inter * 2, 256);
            rc.dfly_top1_pair = try rc.scratch_arena.alloc(16, 256);
            rc.dfly_top1_gathered = try rc.scratch_arena.alloc(@max(@as(usize, tp_world), 4) * 16, 256);
            rc.dfly_draft_tokens = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * 4, 256);
            rc.dfly_draft_vals = try rc.scratch_arena.alloc(hy_dfly.MAX_SPEC_TOKENS * 4, 256);
            rc.dfly_argmax_v = .{ .offset = rc.dfly_top1_pair.offset, .va = rc.dfly_top1_pair.va, .size = 4 };
            rc.dfly_argmax_i = .{ .offset = rc.dfly_top1_pair.offset + 4, .va = rc.dfly_top1_pair.va + 4, .size = 4 };
            rc.dfly_conf_logit = try rc.scratch_arena.alloc(4, 256);

            ranks[ri] = rc;
            init_count += 1;
        }

        const rt = try allocator.create(Hy41Runtime);
        var eng_buckets_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]i32 = @splat(&.{});
        var eng_rows_slots: [hy_cfg.MAX_ENGRAM_LAYERS][]u8 = @splat(&.{});
        var eng_rows_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null);
        var eng_hashes_gtt: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.GpuBuf = @splat(null);
        var eng_bcast_sig: [hy_cfg.MAX_ENGRAM_LAYERS]?hal.Signal = @splat(null);
        var eng_bcast_peer_ok = (tp_world <= 4);
        if (cfg.num_engram_layers > 0 and eng_bcast_peer_ok) {
            for (1..tp_world) |ri| {
                _ = device.enablePeerAccess(@intCast(ri), 0, ranks[ri].scratch_arena.buf) catch {
                    eng_bcast_peer_ok = false;
                    break;
                };
            }
        }
        for (0..cfg.num_engram_layers) |es| {
            const rb_bytes = mb * eng_cols * eng_row_b;
            const hb_bytes = mb * eng_cols * 4;
            if (eng_bcast_peer_ok) {
                if (device.allocMem(0, rb_bytes, .host_pinned)) |gbuf| {
                    if (gbuf.host_ptr != null) {
                        eng_rows_gtt[es] = gbuf;
                    } else {
                        device.freeMem(gbuf);
                        eng_bcast_peer_ok = false;
                    }
                } else |_| {
                    eng_bcast_peer_ok = false;
                }
                if (eng_bcast_peer_ok) {
                    if (device.allocMem(0, hb_bytes, .host_pinned)) |hbuf| {
                        if (hbuf.host_ptr != null) {
                            eng_hashes_gtt[es] = hbuf;
                        } else {
                            device.freeMem(hbuf);
                            eng_bcast_peer_ok = false;
                        }
                    } else |_| {
                        eng_bcast_peer_ok = false;
                    }
                }
                if (eng_bcast_peer_ok) {
                    eng_bcast_sig[es] = device.allocSignal(0) catch null;
                    if (eng_bcast_sig[es] == null) eng_bcast_peer_ok = false;
                }
            }
            if (eng_rows_gtt[es]) |gbuf| {
                eng_rows_slots[es] = gbuf.host_ptr.?[0..rb_bytes];
            } else {
                eng_rows_slots[es] = try allocator.alloc(u8, rb_bytes);
            }
            if (eng_hashes_gtt[es]) |hbuf| {
                eng_buckets_slots[es] = @as([*]i32, @ptrCast(@alignCast(hbuf.host_ptr.?)))[0 .. mb * eng_cols];
            } else {
                eng_buckets_slots[es] = try allocator.alloc(i32, mb * eng_cols);
            }
        }
        const max_new_grps = (mb + cfg.compress_ratio - 1) / cfg.compress_ratio + 1;
        rt.* = .{
            .allocator = allocator,
            .io = io,
            .device = device,
            .tp_group = tp_group,
            .cfg = cfg,
            .max_seq_len = max_seq_len,
            .max_batch = max_batch,
            .kv_i8 = kv_i8,
            .is_fitq2 = manifest.is_fitq2,
            .prof_enabled = blk_p: {
                const pv = util.env.getSlice("HIX2_HY41_PROF") orelse "0";
                break :blk_p std.mem.eql(u8, pv, "1") or util.env.parseBoolTrue(pv);
            },
            .prof_level = blk_pl: {
                const pv = util.env.getSlice("HIX2_HY41_PROF") orelse "0";
                if (std.mem.eql(u8, pv, "2")) break :blk_pl 2;
                if (std.mem.eql(u8, pv, "1") or util.env.parseBoolTrue(pv)) break :blk_pl 1;
                break :blk_pl 0;
            },
            .ranks = ranks,
            .kfd_evicted_start_ms = ebpf_monitor.readEvictedMsSelf(io, allocator),
            .eng_buckets_slots = eng_buckets_slots,
            .eng_rows_slots = eng_rows_slots,
            .eng_rows_gtt = eng_rows_gtt,
            .eng_hashes_gtt = eng_hashes_gtt,
            .eng_bcast_sig = eng_bcast_sig,
            .eng_bcast_peer_ok = eng_bcast_peer_ok,
            .idx_host = try allocator.alloc(i32, mb * cfg.candidate_topk),
            .pos3d_host = try allocator.alloc(i32, 3 * mb),
            .idx_grp_pos3d_host = try allocator.alloc(i32, 3 * max_new_grps),
            .dfly_idx_host = try allocator.alloc(i32, hy_dfly.MAX_SPEC_TOKENS * dfly_key_cap),
            .dfly_topk_row_host = try allocator.alloc(i32, cfg.candidate_topk),
        };
        if (cfg.num_engram_layers > 0) {
            rt.eng_thread = std.Thread.spawn(.{}, engramWorkerMain, .{rt}) catch null;
        }
        for (ranks, 0..) |*rc, ri| {
            rt.ar_queues[ri] = rc.q;
            rt.ar_sigs[ri] = rc.sig;
        }
        if (rt.prof_level == 2) {
            rt.device.setQueueProfiling(rt.ranks[0].q, true);
            for (0..24) |si| {
                rt.prof_ts_l10[si] = try rt.device.allocSignal(0);
                rt.prof_ts_l13[si] = try rt.device.allocSignal(0);
            }
            for (0..8) |si| {
                rt.prof_ts_dfly[si] = try rt.device.allocSignal(0);
            }
            // Note: keep prof_enabled false in level 2 so host syncAll barriers never fire inside layers.
            rt.prof_enabled = false;
        }
        return rt;
    }

    pub fn deinit(self: *Hy41Runtime) void {
        if (self.prof_level == 2) {
            self.device.setQueueProfiling(self.ranks[0].q, false);
        }
        for (0..24) |si| {
            if (self.prof_ts_l10[si]) |s| self.device.freeSignal(0, s);
            if (self.prof_ts_l13[si]) |s| self.device.freeSignal(0, s);
        }
        for (0..8) |si| {
            if (self.prof_ts_dfly[si]) |s| self.device.freeSignal(0, s);
        }
        if (self.eng_thread) |th| {
            self.eng_mu.lockUncancelable(self.io);
            self.eng_stop = true;
            self.eng_cv.broadcast(self.io);
            self.eng_mu.unlock(self.io);
            th.join();
            self.eng_thread = null;
        }
        self.allocator.free(self.dfly_topk_row_host);
        self.allocator.free(self.dfly_idx_host);
        self.allocator.free(self.idx_grp_pos3d_host);
        self.allocator.free(self.pos3d_host);
        self.allocator.free(self.idx_host);
        for (0..hy_cfg.MAX_ENGRAM_LAYERS) |es| {
            if (self.eng_bcast_sig[es]) |s| self.device.freeSignal(0, s);
            if (self.eng_rows_gtt[es]) |gbuf| {
                self.device.freeMem(gbuf);
            } else if (self.eng_rows_slots[es].len > 0) {
                self.allocator.free(self.eng_rows_slots[es]);
            }
            if (self.eng_hashes_gtt[es]) |hbuf| {
                self.device.freeMem(hbuf);
            } else if (self.eng_buckets_slots[es].len > 0) {
                self.allocator.free(self.eng_buckets_slots[es]);
            }
        }
        for (self.ranks) |*rc| {
            rc.graph_cache.deinit();
            rc.scratch_arena.deinit(self.device);
            rc.kv_arena.deinit(self.device);
            rc.weights.deinit();
            self.device.freeSignal(rc.dev_idx, rc.sig);
            self.device.destroyQueue(rc.q);
        }
        if (self.steer) |*st| {
            st.deinit();
            self.steer = null;
        }
        self.allocator.free(self.ranks);
        self.tp_group.deinit();
        self.allocator.destroy(self);
    }

    fn syncAll(self: *Hy41Runtime) !void {
        for (self.ranks) |*rc| {
            try self.device.submitBarrier(rc.q, &.{}, &rc.sig);
            try self.device.waitSignal(rc.q, &rc.sig, 60 * 1_000_000_000);
        }
    }

    fn allReduceF16(self: *Hy41Runtime, get_va: fn (*const RankCtx) u64, n_elems: usize) !void {
        if (self.ranks.len <= 1) return;
        for (self.ranks, 0..) |*rc, ri| {
            const va = get_va(rc);
            self.ar_in_vas[ri] = va;
            self.ar_out_vas[ri] = va;
        }
        try self.tp_group.allReduceF16Async(
            self.ar_in_vas[0..self.ranks.len],
            self.ar_out_vas[0..self.ranks.len],
            n_elems,
            self.ar_queues[0..self.ranks.len],
        );
    }

    fn getStreamsVa(rc: *const RankCtx) u64 {
        return rc.streams.va;
    }
    fn getProjOutVa(rc: *const RankCtx) u64 {
        return rc.proj_out.va;
    }
    fn getDflyBlocksVa(rc: *const RankCtx) u64 {
        return rc.dfly_blocks.va;
    }
    fn getDflyPrevEmbVa(rc: *const RankCtx) u64 {
        return rc.dfly_prev_emb.va;
    }
    fn getDflyLcLowVa(rc: *const RankCtx) u64 {
        return rc.dfly_lc_low.va;
    }

    pub fn hasDfly21(self: *const Hy41Runtime) bool {
        return self.ranks.len > 0 and self.ranks[0].weights.dfly.loaded;
    }

    pub fn updateKfdEvictedDelta(self: *Hy41Runtime) void {
        const cur = ebpf_monitor.readEvictedMsSelf(self.io, self.allocator);
        self.stats.kfd_evicted_ms_delta = cur -| self.kfd_evicted_start_ms;
    }

    fn dflySlotForTargetLayer(self: *const Hy41Runtime, li: usize) ?usize {
        for (0..self.cfg.dfly.num_hidden_layers) |dl| {
            if (self.cfg.dfly.target_kv_layers[dl] == li) return dl;
        }
        return null;
    }

    fn beginGraphSeg(self: *Hy41Runtime, rc: *RankCtx, key: Hy41SegKey, pos_base: u32, k_len: u32) !bool {
        var is_hit = false;
        const ent = try rc.graph_cache.acquire(self.allocator, self.device, rc.dev_idx, key, &is_hit);
        const slot = (@intFromPtr(ent) - @intFromPtr(&rc.graph_cache.entries[0])) / @sizeOf(Hy41GraphCache.Entry);
        if (is_hit) {
            self.stats.graph_hits += 1;
            const hp = ent.graph.kernarg_buf.host_ptr orelse return false;
            const plen = rc.graph_patch_lens[slot];
            for (rc.graph_patches[slot][0..plen]) |p| {
                const off: usize = p.ka_off;
                const val: u32 = switch (p.kind) {
                    .slot_base, .ring_start => pos_base,
                    .k_len => k_len,
                };
                std.mem.writeInt(u32, hp[off .. off + 4][0..4], val, .little);
            }
            try self.device.replayGraph(rc.q, &ent.graph, null);
            return true;
        }
        self.stats.graph_misses += 1;
        rc.graph_patch_lens[slot] = 0;
        rc.active_graph = &ent.graph;
        rc.active_graph_slot = slot;
        try self.device.beginGraphCapture(rc.q, &ent.graph);
        return false;
    }

    fn abortGraphSeg(self: *Hy41Runtime, rc: *RankCtx) void {
        if (rc.active_graph == null) return;
        rc.active_graph = null;
        _ = self.device.endGraphCapture(rc.q) catch {};
    }

    fn recordSegPatch(rc: *RankCtx, field_byte_off: usize, kind: Hy41PatchKind) void {
        const g = rc.active_graph orelse return;
        const slot = rc.active_graph_slot;
        const idx = rc.graph_patch_lens[slot];
        if (idx >= rc.graph_patches[slot].len) return;
        rc.graph_patches[slot][idx] = .{
            .ka_off = @intCast(@as(usize, g.last_ka_off) + field_byte_off),
            .kind = kind,
        };
        rc.graph_patch_lens[slot] = idx + 1;
    }

    fn endAndReplayGraphSeg(self: *Hy41Runtime, rc: *RankCtx) !void {
        const g = rc.active_graph orelse return;
        rc.active_graph = null;
        try self.device.endGraphCapture(rc.q);
        try self.device.replayGraph(rc.q, g, null);
    }

    fn submitQuantXRowCached(self: *Hy41Runtime, rc: *RankCtx, x_va: u64, m: u32, k_in: u32, flags: u32) !void {
        const dt_flags = flags & 10;
        const cacheable = (x_va == rc.h_norm.va) or (x_va == rc.eng_normed.va);
        if (cacheable and rc.i8_xq_va == x_va and rc.i8_xq_m == m and rc.i8_xq_k == k_in and rc.i8_xq_flags == dt_flags) {
            return;
        }
        const qxa = hy_abi.Hix2Hy41DenseArgs{
            .x_va = x_va,
            .out_va = rc.i8_xq.va,
            .m_tokens = m,
            .k_in = k_in,
            .flags = dt_flags,
        };
        try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.quant_x_row, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qxa), null);
        if (cacheable) {
            rc.i8_xq_va = x_va;
            rc.i8_xq_m = m;
            rc.i8_xq_k = k_in;
            rc.i8_xq_flags = dt_flags;
        } else {
            rc.i8_xq_va = 0;
        }
    }

    fn launchBf16Gemv(
        self: *Hy41Runtime,
        rc: *RankCtx,
        x_va: u64,
        w_va: u64,
        bias_va: u64,
        out_va: u64,
        m: u32,
        n_out: u32,
        k_in: u32,
        out_row_offset: u32,
        out_stride: u32,
        flags: u32,
    ) !void {
        return self.launchBf16GemvOpts(rc, x_va, w_va, bias_va, out_va, m, n_out, k_in, out_row_offset, out_stride, flags, true);
    }

    fn launchBf16GemvOpts(
        self: *Hy41Runtime,
        rc: *RankCtx,
        x_va: u64,
        w_va: u64,
        bias_va: u64,
        out_va: u64,
        m: u32,
        n_out: u32,
        k_in: u32,
        out_row_offset: u32,
        out_stride: u32,
        flags: u32,
        barrier: bool,
    ) !void {
        const d_opts = hal.DispatchOpts{ .flush_doorbell = false, .barrier = barrier };
        const a = hy_abi.Hix2Hy41DenseArgs{
            .x_va = x_va,
            .w_va = w_va,
            .bias_va = bias_va,
            .out_va = out_va,
            .m_tokens = m,
            .n_out = n_out,
            .k_in = k_in,
            .out_row_offset = out_row_offset,
            .flags = flags,
            .out_stride = out_stride,
        };
        const max_xq_bytes: usize = @as(usize, self.max_batch) * 4096;
        const max_wq_bytes: usize = 4096 * 4096;
        if (m >= 128 and (k_in & 63) == 0 and (x_va & 15) == 0 and (w_va & 15) == 0 and
            (@as(usize, m) * k_in <= max_xq_bytes) and (@as(usize, n_out) * k_in <= max_wq_bytes))
        {
            const qwa = hy_abi.Hix2Hy41DenseArgs{
                .w_va = w_va,
                .out_va = rc.i8_wq.va,
                .n_out = n_out,
                .k_in = k_in,
            };
            const ga = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.i8_xq.va,
                .w_va = rc.i8_wq.va,
                .bias_va = bias_va,
                .out_va = out_va,
                .m_tokens = m,
                .n_out = n_out,
                .k_in = k_in,
                .out_row_offset = out_row_offset,
                .flags = flags,
                .out_stride = out_stride,
            };
            try self.submitQuantXRowCached(rc, x_va, m, k_in, flags);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.quant_w_bf16_row, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qwa), null);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.i8_row_gemm_128x128, .{ (n_out + 127) / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ga), null);
        } else if (m >= 32) {
            try self.device.submitKernelEx(rc.q, rc.kernels.dense.bf16_gemm_bm64n64, .{ (n_out + 63) / 64, (m + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null, d_opts);
        } else if (m >= 2) {
            try self.device.submitKernelEx(rc.q, rc.kernels.dense.bf16_gemm, .{ (n_out + 3) / 4, (m + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null, d_opts);
        } else {
            try self.device.submitKernelEx(rc.q, rc.kernels.dense.bf16_gemv, .{ (n_out + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null, d_opts);
        }
    }

    fn launchFp8Gemv(
        self: *Hy41Runtime,
        rc: *RankCtx,
        w_va: u64,
        sc_va: u64,
        x_va: u64,
        out_va: u64,
        m: u32,
        n_out: u32,
        k_in: u32,
    ) !void {
        const a = hy_abi.Hix2Hy41Fp8B128Args{
            .w_e4m3_va = w_va,
            .w_scale_bf16_va = sc_va,
            .x_f16_va = x_va,
            .out_va = out_va,
            .m_tokens = m,
            .n_out = n_out,
            .k_in = k_in,
        };
        const max_xq_bytes: usize = @as(usize, self.max_batch) * 4096;
        const max_wq_bytes: usize = 4096 * 4096;
        if (m >= 128 and (k_in & 63) == 0 and (x_va & 15) == 0 and (w_va & 15) == 0 and
            (@as(usize, m) * k_in <= max_xq_bytes) and (@as(usize, n_out) * k_in <= max_wq_bytes))
        {
            const qwa = hy_abi.Hix2Hy41Fp8B128Args{
                .w_e4m3_va = w_va,
                .w_scale_bf16_va = sc_va,
                .out_va = rc.i8_wq.va,
                .n_out = n_out,
                .k_in = k_in,
            };
            const ga = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.i8_xq.va,
                .w_va = rc.i8_wq.va,
                .out_va = out_va,
                .m_tokens = m,
                .n_out = n_out,
                .k_in = k_in,
            };
            try self.submitQuantXRowCached(rc, x_va, m, k_in, 0);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.quant_w_fp8_b128_row, .{ n_out, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qwa), null);
            try self.device.submitKernel(rc.q, rc.kernels.i8_gemm.i8_row_gemm_128x128, .{ (n_out + 127) / 128, (m + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ga), null);
        } else if (m >= 32) {
            try self.device.submitKernel(rc.q, rc.kernels.fp8.gemm_bm64n64, .{ (n_out + 63) / 64, (m + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
        } else if (m >= 2) {
            try self.device.submitKernel(rc.q, rc.kernels.fp8.gemm, .{ (n_out + 3) / 4, (m + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null);
        } else {
            try self.device.submitKernel(rc.q, rc.kernels.fp8.gemv, .{ (n_out + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), null);
        }
    }

    fn launchRmsNorm(self: *Hy41Runtime, rc: *RankCtx, x_va: u64, w_va: u64, out_va: u64, n_rows: u32, dim: u32, eps: f32) !void {
        return self.launchRmsNormOpts(rc, x_va, w_va, out_va, n_rows, dim, eps, true);
    }

    fn launchRmsNormOpts(self: *Hy41Runtime, rc: *RankCtx, x_va: u64, w_va: u64, out_va: u64, n_rows: u32, dim: u32, eps: f32, barrier: bool) !void {
        // io_is_bf16 = 2: FP16 activations, BF16 norm weights (exact checkpoint dtype).
        const a = hy_abi.Hix2Hy41RmsNormArgs{
            .x_va = x_va,
            .w_va = w_va,
            .out_va = out_va,
            .n_rows = n_rows,
            .dim = dim,
            .eps = eps,
            .io_is_bf16 = 2,
        };
        if (out_va == rc.h_norm.va) rc.i8_xq_va = 0;
        try self.device.submitKernelEx(rc.q, rc.kernels.mla.rmsnorm, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null, .{ .flush_doorbell = false, .barrier = barrier });
    }

    fn gatherEngramSlot(self: *Hy41Runtime, slot: usize, tokens: []const u32, history: []const u32, pos_base: u32) void {
        const r0 = &self.ranks[0];
        const hasher = &(r0.weights.engram_hasher orelse return);
        var tbl = &(r0.weights.engram_tables[slot] orelse return);
        const m: usize = tokens.len;
        const eng_cols: usize = hasher.num_hash_cols;
        const row_bytes: usize = @intCast(self.cfg.engramRowBytes());
        const h_before = tbl.cache.hits;
        const m_before = tbl.cache.misses;
        for (0..m) |mi| {
            const pos: usize = pos_base + mi;
            var ngram_toks: [hy_cfg.MAX_ENGRAM_ORDERS]u32 = @splat(hy_engram.DOC_START_SENTINEL);
            for (0..self.cfg.engram_max_ngram_size) |k| {
                if (k <= pos) {
                    const hp = pos - k;
                    ngram_toks[k] = if (hp >= pos_base) tokens[hp - pos_base] else if (hp < history.len) history[hp] else hy_engram.DOC_START_SENTINEL;
                }
            }
            const b_dst = self.eng_buckets_slots[slot][mi * eng_cols .. (mi + 1) * eng_cols];
            hasher.hashToken(slot, ngram_toks[0..self.cfg.engram_max_ngram_size], b_dst);
        }
        const used_buckets = self.eng_buckets_slots[slot][0 .. m * eng_cols];
        const used_rows = self.eng_rows_slots[slot][0 .. m * eng_cols * row_bytes];
        tbl.gatherRows(used_buckets, used_rows) catch |err| {
            self.eng_slot_err[slot] = err;
            return;
        };
        self.eng_slot_err[slot] = null;
        self.eng_slot_hits[slot] = tbl.cache.hits - h_before;
        self.eng_slot_misses[slot] = tbl.cache.misses - m_before;
    }

    fn engramWorkerMain(self: *Hy41Runtime) void {
        while (true) {
            self.eng_mu.lockUncancelable(self.io);
            while (!self.eng_stop and self.eng_job_started_gen == self.eng_job_gen) {
                self.eng_cv.waitUncancelable(self.io, &self.eng_mu);
            }
            if (self.eng_stop) {
                self.eng_mu.unlock(self.io);
                return;
            }
            const gen = self.eng_job_gen;
            self.eng_job_started_gen = gen;
            const toks = self.eng_job_tokens;
            const hist = self.eng_job_history;
            const pb = self.eng_job_pos_base;
            self.eng_mu.unlock(self.io);

            for (0..self.cfg.num_engram_layers) |slot| {
                self.gatherEngramSlot(slot, toks, hist, pb);
                self.eng_mu.lockUncancelable(self.io);
                self.eng_slot_done[slot] = gen;
                self.eng_cv.broadcast(self.io);
                self.eng_mu.unlock(self.io);
            }
        }
    }

    fn submitEngramJob(self: *Hy41Runtime, tokens: []const u32, history: []const u32, pos_base: u32) void {
        if (self.cfg.num_engram_layers == 0) return;
        if (self.eng_thread == null) {
            const t0 = util.common.nowNs();
            for (0..self.cfg.num_engram_layers) |slot| {
                self.gatherEngramSlot(slot, tokens, history, pos_base);
                self.eng_slot_done[slot] = self.eng_job_gen + 1;
            }
            self.eng_job_gen += 1;
            self.eng_job_active = true;
            const dt_ns = util.common.nowNs() - t0;
            if (dt_ns > 0) self.stats.engram_stall_ns += @intCast(dt_ns);
            return;
        }
        self.eng_mu.lockUncancelable(self.io);
        self.eng_job_tokens = tokens;
        self.eng_job_history = history;
        self.eng_job_pos_base = pos_base;
        self.eng_job_gen += 1;
        self.eng_job_active = true;
        self.eng_cv.broadcast(self.io);
        self.eng_mu.unlock(self.io);
    }

    fn waitAndBroadcastEngramSlot(self: *Hy41Runtime, slot: usize, m: usize) !void {
        const gen = self.eng_job_gen;
        const t0 = util.common.nowNs();
        if (self.eng_thread != null) {
            self.eng_mu.lockUncancelable(self.io);
            while (self.eng_slot_done[slot] < gen) {
                self.eng_cv.waitUncancelable(self.io, &self.eng_mu);
            }
            self.eng_mu.unlock(self.io);
        }
        if (self.eng_slot_err[slot]) |err| return err;
        const r0 = &self.ranks[0];
        const hasher = &(r0.weights.engram_hasher orelse return);
        const eng_cols: usize = hasher.num_hash_cols;
        const row_bytes: usize = @intCast(self.cfg.engramRowBytes());
        const used_buckets = self.eng_buckets_slots[slot][0 .. m * eng_cols];
        const used_rows = self.eng_rows_slots[slot][0 .. m * eng_cols * row_bytes];
        self.stats.engram_hits += self.eng_slot_hits[slot];
        self.stats.engram_misses += self.eng_slot_misses[slot];
        self.stats.engram_bytes_read += self.eng_slot_misses[slot] * row_bytes;
        const rows_gtt = self.eng_rows_gtt[slot];
        const hashes_gtt = self.eng_hashes_gtt[slot];
        const bsig = self.eng_bcast_sig[slot];
        if (self.eng_bcast_peer_ok and rows_gtt != null and hashes_gtt != null and bsig != null and
            (used_rows.len & 15) == 0 and (std.mem.sliceAsBytes(used_buckets).len & 15) == 0)
        {
            if (comptime @import("builtin").cpu.arch == .x86_64) {
                asm volatile ("sfence" ::: .{ .memory = true });
            } else if (comptime @import("builtin").cpu.arch == .aarch64) {
                asm volatile ("dmb ishst" ::: .{ .memory = true });
            }
            const g_hp: *const volatile u8 = @ptrCast(rows_gtt.?.host_ptr.?);
            _ = g_hp.*;
            const h_vec16: u32 = @intCast(std.mem.sliceAsBytes(used_buckets).len >> 4);
            const r_vec16: u32 = @intCast(used_rows.len >> 4);
            const h_args = hy_abi.Hix2Hy41EngramArgs{
                .rows_va = hashes_gtt.?.va,
                .out_va = self.ranks[0].eng_hashes[slot].va,
                .proj_va = if (self.ranks.len > 1) self.ranks[1].eng_hashes[slot].va else 0,
                .hidden_va = if (self.ranks.len > 2) self.ranks[2].eng_hashes[slot].va else 0,
                .norm_w_va = if (self.ranks.len > 3) self.ranks[3].eng_hashes[slot].va else 0,
                .dim = h_vec16,
            };
            const r_args = hy_abi.Hix2Hy41EngramArgs{
                .rows_va = rows_gtt.?.va,
                .out_va = self.ranks[0].eng_rows[slot].va,
                .proj_va = if (self.ranks.len > 1) self.ranks[1].eng_rows[slot].va else 0,
                .hidden_va = if (self.ranks.len > 2) self.ranks[2].eng_rows[slot].va else 0,
                .norm_w_va = if (self.ranks.len > 3) self.ranks[3].eng_rows[slot].va else 0,
                .dim = r_vec16,
            };
            const gh: u32 = @min(@as(u32, 256), (h_vec16 + 255) / 256);
            const gr: u32 = @min(@as(u32, 256), (r_vec16 + 255) / 256);
            try self.device.submitKernel(r0.q, r0.kernels.engram.bcast4_u4, .{ @max(gh, 1), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&h_args), null);
            try self.device.submitKernel(r0.q, r0.kernels.engram.bcast4_u4, .{ @max(gr, 1), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), &self.eng_bcast_sig[slot].?);
            // GPU-0 sig_pool_buf is only mapped on dev 0; wait locally before ranks 1..3 read VRAM.
            try self.device.waitSignal(r0.q, &self.eng_bcast_sig[slot].?, 60 * 1_000_000_000);
        } else {
            for (self.ranks) |*rc| {
                try self.device.copyH2D(rc.scratch_arena.buf, rc.eng_hashes[slot].offset, std.mem.sliceAsBytes(used_buckets));
                try self.device.copyH2D(rc.scratch_arena.buf, rc.eng_rows[slot].offset, used_rows);
            }
        }
        self.stats.engram_bcast_bytes += used_rows.len * (self.ranks.len -| 1);
        const dt_ns = util.common.nowNs() - t0;
        if (dt_ns > 0) self.stats.engram_stall_ns += @intCast(dt_ns);
    }

    fn waitEngramAll(self: *Hy41Runtime) void {
        if (!self.eng_job_active) return;
        const gen = self.eng_job_gen;
        if (self.eng_thread != null) {
            self.eng_mu.lockUncancelable(self.io);
            for (0..self.cfg.num_engram_layers) |slot| {
                while (self.eng_slot_done[slot] < gen) {
                    self.eng_cv.waitUncancelable(self.io, &self.eng_mu);
                }
            }
            self.eng_mu.unlock(self.io);
        }
        self.eng_job_active = false;
    }

    fn buildAndUploadIndicesTo(
        self: *Hy41Runtime,
        rc: *RankCtx,
        dst_slice: arena_mod.VramSlice,
        is_sparse: bool,
        m: u32,
        pos_base: u32,
        k_len: u32,
    ) !void {
        const cap: usize = @min(@as(usize, k_len), @as(usize, self.cfg.candidate_topk));
        for (0..m) |mi| {
            const cur_pos: u32 = pos_base + @as(u32, @intCast(mi));
            const row = self.idx_host[mi * cap .. (mi + 1) * cap];
            if (is_sparse) {
                const avail: u32 = @min(cur_pos + 1, k_len);
                const start: u32 = (cur_pos + 1) - avail;
                for (0..avail) |k| row[k] = @intCast(start + @as(u32, @intCast(k)));
                for (avail..cap) |k| row[k] = -1;
            } else {
                const win = self.cfg.sliding_window;
                const ring_cap = self.cfg.sliding_window + self.max_batch;
                const avail: u32 = @min(cur_pos + 1, @min(win, k_len));
                const start: u32 = (cur_pos + 1) - avail;
                for (0..avail) |k| row[k] = @intCast((start + @as(u32, @intCast(k))) % ring_cap);
                for (avail..cap) |k| row[k] = -1;
            }
        }
        try self.device.copyH2D(rc.scratch_arena.buf, dst_slice.offset, std.mem.sliceAsBytes(self.idx_host[0 .. @as(usize, m) * cap]));
    }

    /// Save the trailing `(pos_base + token_count) % R` token keys strictly on GPU via
    /// `hix2_hy41_add_f16` copy mode (`flags=2`) — eliminates all 12 host-GPU sync stalls/tok!
    fn saveIndexerTailGpu(self: *Hy41Runtime, rc: *RankCtx, li: usize, pos_base: u32, token_count: u32) !void {
        const R: u32 = self.cfg.compress_ratio;
        const D: u32 = self.cfg.index_head_dim;
        const rem_post: u32 = (pos_base + token_count) % R;
        if (rem_post == 0) return;
        const total_tok: u32 = (pos_base % R) + token_count;
        const start_row: u64 = total_tok - rem_post;
        const cp_a = hy_abi.Hix2Hy41DenseArgs{
            .x_va = rc.idx_recent[li].va + start_row * D * 2,
            .out_va = rc.idx_tail[li].va,
            .m_tokens = rem_post,
            .n_out = D,
            .flags = 2,
        };
        try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (D + 255) / 256, rem_post, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_a), null);
    }

    /// Launch `pool_gated` + `mrope_tail64` on newly completed groups for sparse layer `li`.
    fn poolCompletedIndexerGroups(
        self: *Hy41Runtime,
        rc: *RankCtx,
        li: usize,
        pos_base: u32,
        token_count: u32,
    ) !void {
        const lv = &rc.weights.layers[li];
        const R: u32 = self.cfg.compress_ratio;
        const D: u32 = self.cfg.index_head_dim;
        const rem_pre: u32 = pos_base % R;
        const total_tok: u32 = rem_pre + token_count;
        const n_new_grps: u32 = total_tok / R;
        if (n_new_grps > 0) {
            const first_grp: u32 = pos_base / R;
            const grp_va = rc.idx_k[li].va + @as(u64, first_grp) * D * 2;
            const pa = hy_abi.Hix2Hy41IndexerArgs{
                .token_k_va = rc.idx_recent[li].va,
                .val_proj_f32_va = lv.idx_val_proj_f32,
                .gate_proj_f32_va = lv.idx_gate_proj_f32,
                .ape_f32_va = lv.idx_ape_f32,
                .key_norm_f32_va = lv.idx_key_norm_f32,
                .k_grp_va = grp_va,
                .n_groups = n_new_grps,
                .head_dim = D,
                .compress_ratio = R,
                .eps = self.cfg.rms_norm_eps,
            };
            try self.device.submitKernel(rc.q, rc.kernels.indexer.pool_gated, .{ n_new_grps, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa), null);
            const fg_a = hy_abi.Hix2Hy41DflyFuseArgs{
                .out_va = rc.idx_grp_pos3d[li].va,
                .batch_size = first_grp,
                .block_size = n_new_grps,
                .hidden = R,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dfly.fill_grp_pos3d, .{ (n_new_grps + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fg_a), null);
            const mk = hy_abi.Hix2Hy41MropeArgs{
                .x_va = grp_va,
                .pos3d_i32_va = rc.idx_grp_pos3d[li].va,
                .inv_freq_f32_va = rc.inv_freq_sparse.va,
                .m_tokens = n_new_grps,
                .n_heads = 1,
                .head_dim = D,
                .rope_dim = self.cfg.qk_rope_head_dim,
                .sec_h = self.cfg.mrope_section[1],
                .sec_w = self.cfg.mrope_section[2],
            };
            try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ n_new_grps, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mk), null);
        }
    }

    /// Select the committed target top-k row matching `accepted_slot`, clamped to the
    /// last row populated by `forwardGreedyAll` so rejected draft slots are skipped.
    pub fn selectDflyTargetRow(accepted_slot: u32, last_target_row: u32) u32 {
        return @min(accepted_slot, last_target_row);
    }

    /// Whether DFly2.1 confidence-head gating is active for a draft step.
    pub fn isDflyConfidenceGatingActive(
        enable_confidence_head: bool,
        conf_w_va: u64,
        dfly_state: ?*const hy_dfly.Dfly21State,
    ) bool {
        const st = dfly_state orelse return false;
        return enable_confidence_head and conf_w_va != 0 and st.confidence_threshold > 0.0;
    }

    /// Return `true` when `Dfly21State.shouldAcceptConfidence` rejects `confidence_logit`.
    pub fn shouldStopDraftOnConfidence(
        dfly_state: ?*const hy_dfly.Dfly21State,
        confidence_logit: f32,
    ) bool {
        const st = dfly_state orelse return false;
        return !st.shouldAcceptConfidence(confidence_logit);
    }

    /// Commit exact compressed-indexer group pool + tail after speculative verify accepts `emit_count` tokens.
    pub fn commitSpecTail(self: *Hy41Runtime, pos_base: u32, emit_count: u32) !void {
        if (emit_count == 0) return;
        self.last_target_row = selectDflyTargetRow(emit_count - 1, self.last_target_row);
        for (0..self.cfg.num_hidden_layers) |li| {
            if (!self.cfg.isSparseLayer(li)) continue;
            for (self.ranks) |*rc| {
                try self.poolCompletedIndexerGroups(rc, li, pos_base, emit_count);
                try self.saveIndexerTailGpu(rc, li, pos_base, emit_count);
            }
        }
    }

    fn ihcPostAddGridX(hidden: u32, out_va: u64, streams_va: u64) u32 {
        const elems: u32 = if ((hidden & 7) == 0 and ((out_va | streams_va) & 15) == 0)
            hidden >> 3
        else
            hidden;
        return (elems + 255) / 256;
    }

    fn submitMlaSparseAttn(self: *Hy41Runtime, rc: *RankCtx, mla_a: hy_abi.Hix2Hy41MlaArgs, pos_base: u32) !void {
        if (mla_a.is_ring == 0 and mla_a.kv_is_int8 != 0 and pos_base == 0 and mla_a.m_tokens > 2048 and mla_a.k_len == 2048 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64) {
            const m0: u32 = 2048;
            const h = mla_a.n_heads;
            const hm_b: usize = @as(usize, h) * @as(usize, m0);
            const req_bytes: usize =
                align256(hm_b * 576) + align256(hm_b * 4) +
                align256(@as(usize, m0) * 576) + align256(@as(usize, m0) * 4) +
                align256(512 * @as(usize, m0)) +
                align256(hm_b * @as(usize, m0) * 2) + align256(hm_b * @as(usize, m0)) + align256(hm_b * 4);
            if (req_bytes <= rc.moe_gu.size) {
                var da = mla_a;
                da.gate_va = rc.moe_gu.va;
                da.m_tokens = m0;
                da.k_len = m0;
                const tiles: u32 = m0 / 128;
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_prep_q_i8, .{ (m0 + 7) / 8, h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_prep_kv_i8, .{ (m0 + 31) / 32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = false });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_qk_sdot4, .{ tiles, tiles, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_softmax_p8, .{ (m0 + 3) / 4, h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_pv_sdot4, .{ 4, tiles, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                const m_rem: u32 = mla_a.m_tokens - m0;
                var rem_a = mla_a;
                const h_u64: u64 = h;
                rem_a.q_abs_va += @as(u64, m0) * h_u64 * 512 * 2;
                rem_a.q_rope_va += @as(u64, m0) * h_u64 * 64 * 2;
                rem_a.indices_i32_va += @as(u64, m0) * 2048 * 4;
                rem_a.out_va += @as(u64, m0) * h_u64 * 512 * 2;
                rem_a.m_tokens = m_rem;
                rem_a.k_len = 2048;
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.sparse_attn_h8_i8, .{ m_rem, (h + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rem_a), null, .{ .flush_doorbell = false, .barrier = true });
                return;
            }
        }
        if (mla_a.is_ring == 0 and mla_a.kv_is_int8 != 0 and pos_base == 0 and mla_a.m_tokens >= 128 and mla_a.m_tokens <= 2048 and mla_a.k_len == mla_a.m_tokens and mla_a.kv_lora == 512 and mla_a.qk_rope == 64) {
            const m = mla_a.m_tokens;
            const h = mla_a.n_heads;
            const m_pad: usize = (m + 127) & ~@as(usize, 127);
            const hm_b: usize = @as(usize, h) * @as(usize, m);
            const req_bytes: usize =
                align256(hm_b * 576) + align256(hm_b * 4) +
                align256(@as(usize, m) * 576) + align256(@as(usize, m) * 4) +
                align256(512 * m_pad) +
                align256(hm_b * m_pad * 2) + align256(hm_b * m_pad) + align256(hm_b * 4);
            if (req_bytes <= rc.moe_gu.size) {
                var da = mla_a;
                da.gate_va = rc.moe_gu.va;
                const tiles: u32 = @intCast(m_pad / 128);
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_prep_q_i8, .{ (m + 7) / 8, h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_prep_kv_i8, .{ @intCast((m_pad + 31) / 32), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = false });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_qk_sdot4, .{ tiles, tiles, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_softmax_p8, .{ (m + 3) / 4, h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.dense_pv_sdot4, .{ 4, tiles, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&da), null, .{ .flush_doorbell = false, .barrier = true });
                return;
            }
        }
        if (mla_a.is_ring != 0 and mla_a.kv_is_int8 != 0 and mla_a.m_tokens >= 64 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64 and mla_a.k_len == 512 and mla_a.pad0 > 0) {
            const win_len: usize = @as(usize, mla_a.k_len) + @as(usize, mla_a.m_tokens);
            const win_pad: usize = (win_len + 127) & ~@as(usize, 127);
            const mh_b: usize = @as(usize, mla_a.n_heads) * @as(usize, mla_a.m_tokens);
            const req_bytes: usize =
                align256(mh_b * 576) + align256(mh_b * 4) +
                align256(win_len * 576) + align256(win_len * 4) +
                align256(512 * win_pad) +
                align256(mh_b * 640 * 2) + align256(mh_b * 640) + align256(mh_b * 4);
            if (req_bytes <= rc.moe_gu.size) {
                var swa_a = mla_a;
                swa_a.gate_va = rc.moe_gu.va;
                const m = mla_a.m_tokens;
                const h = mla_a.n_heads;
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_prep_q_i8, .{ (m + 7) / 8, h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_prep_kv_i8, .{ @intCast((win_pad + 31) / 32), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_qk_sdot4, .{ 5, (m + 127) / 128, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_softmax_p8, .{ (m + 3) / 4, h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_pv_sdot4, .{ 4, (m + 127) / 128, h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&swa_a), null);
                return;
            }
        }
        if (mla_a.is_ring != 0 and mla_a.kv_is_int8 != 0 and mla_a.m_tokens >= 2 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64 and mla_a.pad0 > 0) {
            if (mla_a.m_tokens <= 8 and mla_a.k_len >= 512 and @as(usize, mla_a.n_heads) * mla_a.m_tokens * 4 <= 1024 and rc.kernels.mla.swa_attn_bm8_i8_split != null and rc.kernels.mla.sparse_attn_reduce != null) {
                const sp_a = hy_abi.Hix2Hy41MlaSplitArgs{
                    .q_abs_va = mla_a.q_abs_va,
                    .q_nope_va = mla_a.q_nope_va,
                    .q_rope_va = mla_a.q_rope_va,
                    .kv_cache_va = mla_a.kv_cache_va,
                    .kv_b_va = mla_a.kv_b_va,
                    .indices_i32_va = mla_a.indices_i32_va,
                    .sink_f32_va = mla_a.sink_f32_va,
                    .gate_va = mla_a.gate_va,
                    .out_va = mla_a.out_va,
                    .kv_scale_va = mla_a.kv_scale_va,
                    .m_tokens = mla_a.m_tokens,
                    .n_heads = mla_a.n_heads,
                    .k_len = mla_a.k_len,
                    .kv_lora = mla_a.kv_lora,
                    .qk_nope = mla_a.qk_nope,
                    .qk_rope = mla_a.qk_rope,
                    .v_dim = mla_a.v_dim,
                    .scale = mla_a.scale,
                    .is_ring = mla_a.is_ring,
                    .ring_start = mla_a.ring_start,
                    .kv_is_int8 = mla_a.kv_is_int8,
                    .pad0 = mla_a.pad0,
                    .partial_va = rc.mla_split_buf.va,
                    .n_splits = 4,
                    .pad1 = 0,
                };
                try self.device.submitKernel(rc.q, rc.kernels.mla.swa_attn_bm8_i8_split.?, .{ mla_a.n_heads, (mla_a.m_tokens + 7) / 8, 4 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaSplitArgs, "ring_start"), .ring_start);
                recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaSplitArgs, "k_len"), .k_len);
                try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_reduce.?, .{ mla_a.n_heads, mla_a.m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                return;
            }
            try self.device.submitKernel(rc.q, rc.kernels.mla.swa_attn_bm8_i8, .{ mla_a.n_heads, (mla_a.m_tokens + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
            recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaArgs, "ring_start"), .ring_start);
            recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaArgs, "k_len"), .k_len);
            return;
        }
        if (mla_a.is_ring == 0 and mla_a.kv_is_int8 != 0 and mla_a.m_tokens >= 2 and mla_a.kv_lora == 512 and mla_a.qk_rope == 64) {
            if (mla_a.m_tokens <= 8 and mla_a.k_len >= 512 and @as(usize, mla_a.n_heads) * mla_a.m_tokens * 8 <= 1024 and rc.kernels.mla.sparse_attn_h8_i8_split != null and rc.kernels.mla.sparse_attn_reduce != null) {
                const sp_a = hy_abi.Hix2Hy41MlaSplitArgs{
                    .q_abs_va = mla_a.q_abs_va,
                    .q_nope_va = mla_a.q_nope_va,
                    .q_rope_va = mla_a.q_rope_va,
                    .kv_cache_va = mla_a.kv_cache_va,
                    .kv_b_va = mla_a.kv_b_va,
                    .indices_i32_va = mla_a.indices_i32_va,
                    .sink_f32_va = mla_a.sink_f32_va,
                    .gate_va = mla_a.gate_va,
                    .out_va = mla_a.out_va,
                    .kv_scale_va = mla_a.kv_scale_va,
                    .m_tokens = mla_a.m_tokens,
                    .n_heads = mla_a.n_heads,
                    .k_len = mla_a.k_len,
                    .kv_lora = mla_a.kv_lora,
                    .qk_nope = mla_a.qk_nope,
                    .qk_rope = mla_a.qk_rope,
                    .v_dim = mla_a.v_dim,
                    .scale = mla_a.scale,
                    .is_ring = mla_a.is_ring,
                    .ring_start = mla_a.ring_start,
                    .kv_is_int8 = mla_a.kv_is_int8,
                    .pad0 = mla_a.pad0,
                    .partial_va = rc.mla_split_buf.va,
                    .n_splits = 8,
                    .pad1 = 0,
                };
                try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_h8_i8_split.?, .{ mla_a.m_tokens, (mla_a.n_heads + 7) / 8, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaSplitArgs, "k_len"), .k_len);
                try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_reduce.?, .{ mla_a.n_heads, mla_a.m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                return;
            }
            if (mla_a.m_tokens >= 8) {
                try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_h8_i8, .{ mla_a.m_tokens, (mla_a.n_heads + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaArgs, "k_len"), .k_len);
                return;
            }
        }
        const hm = mla_a.n_heads * mla_a.m_tokens;
        const n_splits: u32 = if (mla_a.m_tokens <= 4 and mla_a.k_len >= 512 and mla_a.kv_lora <= 512 and hm < 32)
            (if (hm <= 8) 8 else if (hm <= 16) 4 else 2)
        else
            1;
        if (n_splits > 1 and rc.kernels.mla.sparse_attn_split != null and rc.kernels.mla.sparse_attn_reduce != null) {
            const sp_a = hy_abi.Hix2Hy41MlaSplitArgs{
                .q_abs_va = mla_a.q_abs_va,
                .q_nope_va = mla_a.q_nope_va,
                .q_rope_va = mla_a.q_rope_va,
                .kv_cache_va = mla_a.kv_cache_va,
                .kv_b_va = mla_a.kv_b_va,
                .indices_i32_va = mla_a.indices_i32_va,
                .sink_f32_va = mla_a.sink_f32_va,
                .gate_va = mla_a.gate_va,
                .out_va = mla_a.out_va,
                .kv_scale_va = mla_a.kv_scale_va,
                .m_tokens = mla_a.m_tokens,
                .n_heads = mla_a.n_heads,
                .k_len = mla_a.k_len,
                .kv_lora = mla_a.kv_lora,
                .qk_nope = mla_a.qk_nope,
                .qk_rope = mla_a.qk_rope,
                .v_dim = mla_a.v_dim,
                .scale = mla_a.scale,
                .is_ring = mla_a.is_ring,
                .ring_start = mla_a.ring_start,
                .kv_is_int8 = mla_a.kv_is_int8,
                .pad0 = mla_a.pad0,
                .partial_va = rc.mla_split_buf.va,
                .n_splits = n_splits,
                .pad1 = 0,
            };
            try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_split.?, .{ mla_a.n_heads, n_splits, mla_a.m_tokens }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
            if (mla_a.is_ring != 0) recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaSplitArgs, "ring_start"), .ring_start);
            recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaSplitArgs, "k_len"), .k_len);
            try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn_reduce.?, .{ mla_a.n_heads, mla_a.m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
            return;
        }
        try self.device.submitKernel(rc.q, rc.kernels.mla.sparse_attn, .{ mla_a.n_heads, mla_a.m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
        if (mla_a.is_ring != 0) recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaArgs, "ring_start"), .ring_start);
        recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41MlaArgs, "k_len"), .k_len);
    }

    /// Run compressed indexer (`pool_gated` -> `mrope_tail64` -> `score_16h` -> `select_groups`)
    /// for sparse layer `li`. When `pos_base + m <= candidate_topk`, uses exact causal window
    /// after pooling completed groups into `idx_k`.
    inline fn plain8FastKernels(rc: *const RankCtx) hy_fitq2.Plain8FastKernels {
        return .{
            .xor80_u8_to_i8 = rc.kernels.dense.xor80_u8_to_i8,
            .plain8_m8 = rc.kernels.dense.plain8_m8,
            .quant_a8_blk128_fast = rc.kernels.dense.quant_a8_blk128_fast,
            .unrot_out_fast = rc.kernels.dense.unrot_out_fast,
            .moe_unrot_reduce_fast = rc.kernels.dense.moe_unrot_reduce_fast,
            .clamped_swiglu_quant_fast = rc.kernels.dense.clamped_swiglu_quant_fast,
            .verify_bytes_m8 = rc.kernels.dense.verify_bytes_m8,
        };
    }

    fn runCompressedIndexer(
        self: *Hy41Runtime,
        rc: *RankCtx,
        li: usize,
        out_idx_slice: arena_mod.VramSlice,
        m: u32,
        pos_base: u32,
        k_len: u32,
        save_tail: bool,
        skip_causal_fill: bool,
    ) !void {
        const lv = &rc.weights.layers[li];
        const H: u32 = self.cfg.hidden_size;
        const R: u32 = self.cfg.compress_ratio;
        const D: u32 = self.cfg.index_head_dim;
        const nh: u32 = self.cfg.index_n_heads;
        const rem_pre: u32 = pos_base % R;

        if (rem_pre > 0) {
            const cp_in = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.idx_tail[li].va,
                .out_va = rc.idx_recent[li].va,
                .m_tokens = rem_pre,
                .n_out = D,
                .flags = 2,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (D + 255) / 256, rem_pre, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_in), null);
        }
        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.idx_tk_proj, 0, rc.idx_tk.va, m, D, H, 0, 0, 0);
        try self.launchRmsNorm(rc, rc.idx_tk.va, lv.idx_tk_norm, rc.idx_recent[li].va + @as(u64, rem_pre) * D * 2, m, D, self.cfg.rms_norm_eps);
        try self.poolCompletedIndexerGroups(rc, li, pos_base, m);
        if (save_tail) {
            try self.saveIndexerTailGpu(rc, li, pos_base, m);
        }

        if (pos_base + m <= self.cfg.candidate_topk) {
            if (!skip_causal_fill) {
                const cap: u32 = @min(k_len, self.cfg.candidate_topk);
                const fc_a = hy_abi.Hix2Hy41DflyFuseArgs{
                    .out_va = out_idx_slice.va,
                    .batch_size = pos_base,
                    .block_size = k_len,
                    .hidden = cap,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dfly.fill_causal_indices, .{ (cap + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fc_a), null);
            }
            return;
        }

        // Long context (> 2048): 16-head ReLU-weighted compressed group scoring + causal top-511 + own group.
        const n_groups: u32 = (pos_base + m) / R;
        const cand: u32 = self.cfg.candidate_topk;
        const skip_first: u32 = if (pos_base == 0 and m > cand) cand else 0;
        const m_score: u32 = m - skip_first;
        try self.launchBf16Gemv(
            rc,
            rc.q_lora_norm.va + @as(u64, skip_first) * self.cfg.q_lora_rank * 2,
            lv.idx_q_proj,
            0,
            rc.idx_q.va + @as(u64, skip_first) * nh * D * 2,
            m_score,
            nh * D,
            self.cfg.q_lora_rank,
            0,
            0,
            0,
        );
        const mq = hy_abi.Hix2Hy41MropeArgs{
            .x_va = rc.idx_q.va,
            .pos3d_i32_va = rc.pos3d.va,
            .inv_freq_f32_va = rc.inv_freq_sparse.va,
            .m_tokens = m,
            .n_heads = nh,
            .head_dim = D,
            .rope_dim = self.cfg.qk_rope_head_dim,
            .sec_h = self.cfg.mrope_section[1],
            .sec_w = self.cfg.mrope_section[2],
        };
        try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ m * nh, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mq), null);
        try self.launchBf16Gemv(
            rc,
            rc.h_norm.va + @as(u64, skip_first) * H * 2,
            lv.idx_head_w_proj,
            0,
            rc.idx_head_w.va + @as(u64, skip_first) * nh * 2,
            m_score,
            nh,
            H,
            0,
            0,
            0,
        );
        const sc_a = hy_abi.Hix2Hy41IndexerArgs{
            .q_idx_va = rc.idx_q.va + @as(u64, skip_first) * nh * D * 2,
            .head_w_va = rc.idx_head_w.va + @as(u64, skip_first) * nh * 2,
            .k_grp_va = rc.idx_k[li].va,
            .scores_f32_va = rc.idx_scores.va,
            .out_idx_i32_va = out_idx_slice.va + @as(u64, skip_first) * cand * 4,
            .m_tokens = m_score,
            .n_groups = n_groups,
            .n_heads = nh,
            .head_dim = D,
            .compress_ratio = R,
            .group_topk = self.cfg.group_topk,
            .query_pos_base = pos_base + skip_first,
            .eps = self.cfg.rms_norm_eps,
        };
        if (m_score >= 16) {
            try self.device.submitKernel(rc.q, rc.kernels.indexer.score_16h_bm16, .{ (n_groups + 63) / 64, (m_score + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_a), null);
        } else {
            try self.device.submitKernel(rc.q, rc.kernels.indexer.score_16h, .{ (n_groups + 3) / 4, m_score, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sc_a), null);
        }
        try self.device.submitKernel(rc.q, rc.kernels.indexer.select_groups, .{ m_score, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_a), null);
    }

    pub fn attachSteer(
        self: *Hy41Runtime,
        steer_file: []const u8,
        steer_alpha: ?f32,
        steer_layers: ?[]const u8,
        steer_allow_hook_mismatch: bool,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
    ) !void {
        var dev_ids: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        for (self.ranks, 0..) |rc, ri| dev_ids[ri] = rc.dev_idx;
        if (self.steer) |*old| {
            old.deinit();
            self.steer = null;
        }
        self.steer = try hy_steer.Hy41SteerRuntime.init(
            self.allocator,
            self.io,
            self.device,
            &self.cfg,
            steer_file,
            steer_alpha,
            steer_layers,
            steer_allow_hook_mismatch,
            dev_ids[0..self.ranks.len],
            hsaco_dir,
            mem_kind,
            self.max_batch,
        );
    }

    pub fn attachActProg(
        self: *Hy41Runtime,
        prog: *const glp.ActProg,
        hook_point: glp.HookPoint,
        alloc_probe_out: bool,
        mem_kind: hal.MemKind,
    ) !void {
        const st = if (self.steer) |*s| s else return error.SteerRuntimeNotAttached;
        try st.attachActProg(&self.cfg, prog, hook_point, alloc_probe_out, mem_kind);
    }

    fn submitSteerSite(
        self: *Hy41Runtime,
        ri: usize,
        rc: *RankCtx,
        steer_ctxs: []const glp_runtime.GlpStepCtx,
        ap_ctxs: []const glp_runtime.GlpStepCtx,
        site: glp.HookPoint,
        layer_idx: usize,
        m_tokens: u32,
        x_io_va: u64,
        is_single_row: bool,
    ) !void {
        const st = if (self.steer) |*s| s else return;
        const l_u32: u32 = @intCast(layer_idx);
        try st.ranks[ri].submitSiteEx(
            rc.q,
            null,
            false,
            steer_ctxs[ri],
            site,
            l_u32,
            m_tokens,
            x_io_va,
            .f16,
            true,
            is_single_row,
        );
        if (st.act_prog_hook == site) {
            if (st.act_prog_ranks[ri]) |*ap| {
                try ap.submit(rc.q, null, false, ap_ctxs[ri], l_u32, m_tokens, x_io_va, .f16, true);
            }
        }
    }

    /// Forward `tokens` (`1 <= tokens.len <= max_batch`) starting at `pos_base`, returning the
    /// exact global greedy argmax token for the last token in `tokens`.
    pub fn forwardGreedy(self: *Hy41Runtime, tokens: []const u32, history: []const u32, pos_base: u32) !u32 {
        var out: [1]u32 = .{0};
        try self.forwardGreedyAll(tokens, history, pos_base, &out, false, true);
        return out[0];
    }

    /// Forward `tokens` (`1 <= tokens.len <= max_batch`) starting at `pos_base`.
    /// When `out_argmax.len == tokens.len`, computes exact TP-global argmax for EVERY row
    /// (used by DFly2.1 speculative verification); when `out_argmax.len == 1`, computes last row only.
    pub fn forwardGreedyAll(
        self: *Hy41Runtime,
        tokens: []const u32,
        history: []const u32,
        pos_base: u32,
        out_argmax: []u32,
        save_prenorm_last: bool,
        save_tail: bool,
    ) !void {
        return self.forwardGreedyAllSteered(tokens, history, pos_base, out_argmax, save_prenorm_last, save_tail, null);
    }

    pub fn forwardGreedyAllSteered(
        self: *Hy41Runtime,
        tokens: []const u32,
        history: []const u32,
        pos_base: u32,
        out_argmax: []u32,
        save_prenorm_last: bool,
        save_tail: bool,
        steer_alpha: ?f32,
    ) !void {
        const m: u32 = @intCast(tokens.len);
        if (m == 0 or m > self.max_batch) return error.InvalidBatchSize;
        if (pos_base + m > self.max_seq_len) return error.SequenceTooLong;
        if (out_argmax.len != 1 and out_argmax.len != tokens.len) return error.InvalidArgmaxOutputLen;

        const steer_active = (self.steer != null);
        var steer_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{});
        var ap_ctxs: [abi.HIX2_TP_MAX_WORLD]glp_runtime.GlpStepCtx = @splat(.{});
        if (self.steer) |*st| {
            try st.prepareStepUniform(m, steer_alpha, &steer_ctxs, &ap_ctxs);
        }

        const H: u32 = self.cfg.hidden_size;
        const m_usize: usize = tokens.len;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.qkHeadDim())));
        const eng_cols: u32 = (self.cfg.engram_max_ngram_size - 1) * self.cfg.engram_n_head_per_ngram;
        const eng_d: u32 = self.cfg.engramHeadDim();
        const eng_in_dim: u32 = eng_cols * eng_d;

        // 1. Launch pipelined rank-0 disk-Engram worker BEFORE embed/Layer 0.
        // Each slot (layers 1, 11, 21, 31) is awaited right before its layer executes.
        self.submitEngramJob(tokens, history, pos_base);
        defer self.waitEngramAll();

        // Prepare uniform 3D MRoPE positions (T=H=W=pos for text-only).
        for (0..m_usize) |mi| {
            const p: i32 = @intCast(pos_base + @as(u32, @intCast(mi)));
            self.pos3d_host[0 * m_usize + mi] = p;
            self.pos3d_host[1 * m_usize + mi] = p;
            self.pos3d_host[2 * m_usize + mi] = p;
        }

        // 2. Upload token ids & positions; run TP-sharded embed gather + all-reduce.
        for (self.ranks) |*rc| {
            try self.device.copyH2D(rc.scratch_arena.buf, rc.tok_ids.offset, std.mem.sliceAsBytes(tokens));
            try self.device.copyH2D(rc.scratch_arena.buf, rc.pos3d.offset, std.mem.sliceAsBytes(self.pos3d_host[0 .. 3 * m_usize]));
            const ea = hy_abi.Hix2Hy41DenseArgs{
                .w_va = rc.weights.embed_tokens_va,
                .out_va = rc.streams.va,
                .aux_va = rc.tok_ids.va,
                .m_tokens = m,
                .n_out = rc.weights.plan.local_vocab_count,
                .k_in = H,
                .out_row_offset = rc.weights.plan.local_vocab_start,
                .aux_u32 = self.cfg.hc_mult,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.embed_gather_bf16, .{ (H + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ea), null);
        }
        try self.allReduceF16(getStreamsVa, m_usize * self.cfg.hc_mult * H);

        var pf_eng: u64 = 0;
        var pf_attn_comp: u64 = 0;
        var pf_attn_ar: u64 = 0;
        var pf_mlp_dense: u64 = 0;
        var pf_moe_routed: u64 = 0;
        var pf_mlp_ar: u64 = 0;
        var pf_head: i128 = 0;
        var pf_t0: i128 = 0;
        if (self.prof_enabled) {
            try self.syncAll();
        }
        var do_xray = false;
        if (self.prof_level == 2) {
            self.prof_xray_calls += 1;
            if (m >= 512 or (m == 8 and (self.prof_xray_calls == 8 or (self.prof_xray_calls % 32 == 0)))) {
                do_xray = true;
            }
        }
        var xray_l10_armed = false;
        var xray_l13_armed = false;
        // 3. Backbone layers 0..41.
        for (0..self.cfg.num_hidden_layers) |li| {
            const xray_this = do_xray and (li == 10 or li == 13);
            const xray_sigs = if (li == 10) &self.prof_ts_l10 else &self.prof_ts_l13;
            if (xray_this) {
                if (li == 10) xray_l10_armed = true else xray_l13_armed = true;
            }
            const is_sp = self.cfg.isSparseLayer(li);
            const k_len: u32 = if (is_sp)
                @min(pos_base + m, self.cfg.candidate_topk)
            else
                @min(pos_base + m, self.cfg.sliding_window);
            const qk_dim = self.cfg.qkHeadDim();
            const kv_stride = self.cfg.kvCacheDim();

            // Wait for just this layer's Engram slot & upload right before it executes.
            if (self.cfg.engramSlotForLayer(li)) |es| {
                if (self.prof_enabled) pf_t0 = util.common.nowNs();
                try self.waitAndBroadcastEngramSlot(es, m_usize);
                if (self.prof_enabled) pf_eng += @intCast(util.common.nowNs() - pf_t0);
            }
            if (self.prof_enabled) pf_t0 = util.common.nowNs();

            for (self.ranks) |*rc| {
                const lv = &rc.weights.layers[li];
                const local_h: u32 = if (is_sp) rc.weights.plan.local_sparse_heads else rc.weights.plan.local_swa_heads;

                // Optional Engram injection (layers 1, 11, 21, 31) with eps = FLT_EPSILON.
                if (lv.has_engram) {
                    const es = lv.engram_slot;
                    const hn_a = hy_abi.Hix2Hy41EngramArgs{
                        .rows_va = rc.eng_rows[es].va,
                        .hashes_i32_va = rc.eng_hashes[es].va,
                        .norm_w_va = lv.engram.lookup_head_norms_bf16,
                        .out_va = rc.eng_normed.va,
                        .m_tokens = m,
                        .n_heads = eng_cols,
                        .head_dim = eng_d,
                        .eps = self.cfg.engram_norm_eps,
                        .n_hash_cols = eng_cols,
                    };
                    rc.i8_xq_va = 0;
                    try self.device.submitKernel(rc.q, rc.kernels.engram.head_norm_f32, .{ m * eng_cols, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&hn_a), null);
                    // Project key_projs[0..3] + value_proj packed straight into [M, 5, H] via out_stride!
                    // Overlap when m < 128 (no shared i8_wq scratch).
                    const eng_ov = (m < 128);
                    for (0..4) |c| {
                        try self.launchBf16GemvOpts(rc, rc.eng_normed.va, lv.engram.key_projs_w[c], lv.engram.key_projs_b[c], rc.eng_proj.va, m, H, eng_in_dim, @intCast(c * H), (self.cfg.hc_mult + 1) * H, 4, if (c == 0) true else !eng_ov);
                    }
                    try self.launchBf16GemvOpts(rc, rc.eng_normed.va, lv.engram.value_proj_w, lv.engram.value_proj_b, rc.eng_proj.va, m, H, eng_in_dim, self.cfg.hc_mult * H, (self.cfg.hc_mult + 1) * H, 4, !eng_ov);
                    const up_a = hy_abi.Hix2Hy41EngramArgs{
                        .hidden_va = rc.streams.va,
                        .proj_va = rc.eng_proj.va,
                        .hashes_i32_va = rc.eng_hashes[es].va,
                        .norm_w_va = lv.engram.norm_key_bf16,
                        .q_norm_w_va = lv.engram.norm_query_bf16,
                        .pre_gamma_va = lv.engram.pre_gamma_bf16,
                        .hc_scales_va = lv.engram.hc_scales_bf16,
                        .out_va = rc.streams_alt.va,
                        .m_tokens = m,
                        .dim = H,
                        .hc_mult = self.cfg.hc_mult,
                        .eps = self.cfg.engram_norm_eps,
                        .n_hash_cols = eng_cols,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.engram.gated_update, .{ m, self.cfg.hc_mult, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&up_a), null);
                    const tmp = rc.streams;
                    rc.streams = rc.streams_alt;
                    rc.streams_alt = tmp;
                    rc.streams_parity ^= 1;
                }

                const xray_r0 = xray_this and (rc.dev_idx == self.ranks[0].dev_idx);
                if (xray_r0) {
                    if (xray_sigs[0]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false });
                }
                // --- Attention sublayer ---
                const use_attn_graph = !xray_r0 and !steer_active and (m <= 8) and (!is_sp);
                const use_attn_pre_graph = !xray_r0 and !steer_active and (m <= 8) and is_sp;
                const use_attn_post_graph = !xray_r0 and !steer_active and (m <= 8) and is_sp and (pos_base + m <= self.cfg.candidate_topk);
                const attn_seg_id: u16 = @intCast(li * 3);
                var attn_graph_hit = false;
                var attn_pre_hit = false;
                if (use_attn_graph) {
                    const key = Hy41SegKey{
                        .m = m,
                        .seg = attn_seg_id,
                        .aux = rc.streams_parity,
                        .is_full_ctx = @intFromBool(k_len >= 512),
                    };
                    attn_graph_hit = try self.beginGraphSeg(rc, key, pos_base, k_len);
                } else if (use_attn_pre_graph) {
                    const key = Hy41SegKey{
                        .m = m,
                        .seg = attn_seg_id,
                        .aux = 2 | @as(u8, rc.streams_parity),
                        .is_full_ctx = 0,
                    };
                    attn_pre_hit = try self.beginGraphSeg(rc, key, pos_base, k_len);
                }
                if (!attn_graph_hit) {
                    errdefer self.abortGraphSeg(rc);
                    if (!attn_pre_hit) {
                        const ihc_a = hy_abi.Hix2Hy41IhcArgs{
                            .streams_va = rc.streams.va,
                            .fn_f32_va = lv.hc_attn_fn,
                            .base_f32_va = lv.hc_attn_base,
                            .scale_f32_va = lv.hc_attn_scale,
                            .out_va = rc.h.va,
                            .post_f32_va = rc.post_w.va,
                            .m_tokens = m,
                            .hidden = H,
                            .hc_mult = self.cfg.hc_mult,
                            .rms_eps = self.cfg.rms_norm_eps,
                            .hc_eps = self.cfg.hc_eps,
                            .hc_magnitude = self.cfg.hc_magnitude,
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.ihc.pre_mix, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ihc_a), null);
                        try self.launchRmsNorm(rc, rc.h.va, lv.input_ln, rc.h_norm.va, m, H, self.cfg.rms_norm_eps);
                        if (xray_r0) { if (xray_sigs[1]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }

                        // Q/KV projections (overlap disjoint q_a || kv_a for m < 128 where no shared i8 scratch is used).
                        const defer_lgate = (rc.weights.fitq2 != null and m <= 8 and !xray_r0);
                        const overlap_qkv = (m < 128 and !xray_r0);
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.q_a_proj, 0, rc.q_lora.va, m, self.cfg.q_lora_rank, H, 0, 0, 0);
                        if (overlap_qkv) {
                            try self.launchBf16GemvOpts(rc, rc.h_norm.va, lv.kv_a_proj, 0, rc.kv_a_raw.va, m, kv_stride, H, 0, 0, 0, false);
                        }
                        try self.launchRmsNorm(rc, rc.q_lora.va, lv.q_a_ln, rc.q_lora_norm.va, m, self.cfg.q_lora_rank, self.cfg.rms_norm_eps);
                        const sp_kv = hy_abi.Hix2Hy41DenseArgs{
                            .x_va = rc.kv_a_raw.va,
                            .out_va = rc.kv_lat.va,
                            .aux_va = rc.k_rope.va,
                            .m_tokens = m,
                            .n_out = self.cfg.kv_lora_rank,
                            .k_in = self.cfg.qk_rope_head_dim,
                            .aux_u32 = 1,
                        };
                        if (overlap_qkv) {
                            try self.device.submitKernelEx(rc.q, rc.kernels.dense.split_pair_f16, .{ (kv_stride + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_kv), null, .{ .flush_doorbell = false, .barrier = false });
                        }
                        if (xray_r0) { if (xray_sigs[2]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                        if (rc.weights.fitq2) |*f2| {
                            const f2k = &rc.kernels.fitq2.?;
                            const fl = &f2.layers[li];
                            try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, fl.q_b_proj, rc.q_lora_norm.va, rc.q_full.va, m, false, false, true);
                            if (xray_r0) { if (xray_sigs[3]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                            if (!defer_lgate) {
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, fl.linear_gate, rc.h_norm.va, rc.attn_gate.va, m, false, false, true);
                            }
                            if (xray_r0) { if (xray_sigs[4]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                        } else if (lv.is_fp8_attn) {
                            try self.launchFp8Gemv(rc, lv.q_b_proj, lv.q_b_scale, rc.q_lora_norm.va, rc.q_full.va, m, local_h * qk_dim, self.cfg.q_lora_rank);
                            try self.launchFp8Gemv(rc, lv.linear_gate, lv.linear_gate_scale, rc.h_norm.va, rc.attn_gate.va, m, local_h * self.cfg.v_head_dim, H);
                        } else {
                            try self.launchBf16Gemv(rc, rc.q_lora_norm.va, lv.q_b_proj, 0, rc.q_full.va, m, local_h * qk_dim, self.cfg.q_lora_rank, 0, 0, 0);
                            try self.launchBf16Gemv(rc, rc.h_norm.va, lv.linear_gate, 0, rc.attn_gate.va, m, local_h * self.cfg.v_head_dim, H, 0, 0, 0);
                        }
                        if (!overlap_qkv) {
                            try self.launchBf16Gemv(rc, rc.h_norm.va, lv.kv_a_proj, 0, rc.kv_a_raw.va, m, kv_stride, H, 0, 0, 0);
                            try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (kv_stride + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_kv), null);
                        }

                        // Interleaved 3D MRoPE on trailing 64 dims of Q and K_rope + kv_a_ln (all disjoint buffers).
                        const inv_va = if (is_sp) rc.inv_freq_sparse.va else rc.inv_freq_swa.va;
                        const mq = hy_abi.Hix2Hy41MropeArgs{
                            .x_va = rc.q_full.va,
                            .pos3d_i32_va = rc.pos3d.va,
                            .inv_freq_f32_va = inv_va,
                            .m_tokens = m,
                            .n_heads = local_h,
                            .head_dim = qk_dim,
                            .rope_dim = self.cfg.qk_rope_head_dim,
                            .sec_h = self.cfg.mrope_section[1],
                            .sec_w = self.cfg.mrope_section[2],
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ m * local_h, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mq), null);
                        const mk = hy_abi.Hix2Hy41MropeArgs{
                            .x_va = rc.k_rope.va,
                            .pos3d_i32_va = rc.pos3d.va,
                            .inv_freq_f32_va = inv_va,
                            .m_tokens = m,
                            .n_heads = 1,
                            .head_dim = self.cfg.qk_rope_head_dim,
                            .rope_dim = self.cfg.qk_rope_head_dim,
                            .sec_h = self.cfg.mrope_section[1],
                            .sec_w = self.cfg.mrope_section[2],
                        };
                        try self.device.submitKernelEx(rc.q, rc.kernels.mla.mrope_tail64, .{ m, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mk), null, .{ .flush_doorbell = false, .barrier = false });
                        try self.launchRmsNormOpts(rc, rc.kv_lat.va, lv.kv_a_ln, rc.kv_lat.va, m, self.cfg.kv_lora_rank, self.cfg.rms_norm_eps, false);

                        // Split Q_full -> (q_nope, q_rope) overlapped with KV cache store (disjoint buffers).
                        const sp_q = hy_abi.Hix2Hy41DenseArgs{
                            .x_va = rc.q_full.va,
                            .out_va = rc.q_nope.va,
                            .aux_va = rc.q_rope.va,
                            .m_tokens = m,
                            .n_out = self.cfg.qk_nope_head_dim,
                            .k_in = self.cfg.qk_rope_head_dim,
                            .aux_u32 = local_h,
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (qk_dim + 255) / 256, m * local_h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_q), null);

                        // Store latent KV row (FP16 or INT8+FP16 scale).
                        const kvs_a = hy_abi.Hix2Hy41KvStoreArgs{
                            .kv_in_va = rc.kv_lat.va,
                            .k_rope_va = rc.k_rope.va,
                            .cache_va = rc.kv_va[li],
                            .scale_va = rc.kv_scale_va[li],
                            .m_tokens = m,
                            .slot_base = pos_base,
                            .kv_lora = self.cfg.kv_lora_rank,
                            .qk_rope = self.cfg.qk_rope_head_dim,
                            .ring_cap = rc.kv_ring_cap[li],
                            .is_int8 = @intFromBool(self.kv_i8),
                        };
                        try self.device.submitKernelEx(rc.q, rc.kernels.dense.kv_store, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kvs_a), null, .{ .flush_doorbell = false, .barrier = false });
                        recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41KvStoreArgs, "slot_base"), .slot_base);
                        if (use_attn_pre_graph) try self.endAndReplayGraphSeg(rc);
                    }

                    if (xray_r0) { if (xray_sigs[5]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                    // Compressed Indexer (sparse) or SWA-512 ring indices (SWA).
                    const dfly_dl = self.dflySlotForTargetLayer(li);
                    const idx_slice = if (dfly_dl) |dl| rc.dfly_target_topk[dl] else rc.indices_i32;
                    if (is_sp) {
                        try self.runCompressedIndexer(rc, li, idx_slice, m, pos_base, k_len, save_tail, use_attn_post_graph);
                        if (dfly_dl) |dl| {
                            self.last_target_k_len[dl] = k_len;
                            self.last_target_idx_stride[dl] = @min(k_len, self.cfg.candidate_topk);
                        }
                    }
                    if (xray_r0) { if (xray_sigs[6]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }

                    const attn_post_key = Hy41SegKey{
                        .m = m,
                        .seg = @intCast(li * 3 + 2),
                        .aux = if (m == 1 and k_len >= 512) 1 else 0,
                        .is_full_ctx = @intFromBool(k_len >= 512),
                    };
                    const attn_post_hit = if (use_attn_post_graph) try self.beginGraphSeg(rc, attn_post_key, pos_base, k_len) else false;
                    if (!attn_post_hit) {
                    errdefer self.abortGraphSeg(rc);
                    if (use_attn_post_graph) {
                        const fc_a = hy_abi.Hix2Hy41DflyFuseArgs{
                            .out_va = idx_slice.va,
                            .batch_size = pos_base,
                            .block_size = k_len,
                            .hidden = k_len,
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.dfly.fill_causal_indices, .{ (self.cfg.candidate_topk + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fc_a), null);
                        recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41DflyFuseArgs, "batch_size"), .slot_base);
                        recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41DflyFuseArgs, "block_size"), .k_len);
                        recordSegPatch(rc, @offsetOf(hy_abi.Hix2Hy41DflyFuseArgs, "hidden"), .k_len);
                    }

                    // Absorbed Q, Sparse/SWA MLA attention with learnable sink, absorbed V + sigmoid gate.
                    // SWA uses zero-upload causal ring addressing on GPU (pad0=ring_cap, ring_start=pos_base).
                    const mla_a = hy_abi.Hix2Hy41MlaArgs{
                        .q_abs_va = rc.q_abs.va,
                        .q_nope_va = rc.q_nope.va,
                        .q_rope_va = rc.q_rope.va,
                        .kv_cache_va = rc.kv_va[li],
                        .kv_b_va = lv.kv_b_proj,
                        .indices_i32_va = if (is_sp) idx_slice.va else 0,
                        .sink_f32_va = lv.learnable_sink_f32,
                        .gate_va = rc.attn_gate.va,
                        .out_va = rc.attn_read.va,
                        .kv_scale_va = rc.kv_scale_va[li],
                        .m_tokens = m,
                        .n_heads = local_h,
                        .k_len = k_len,
                        .kv_lora = self.cfg.kv_lora_rank,
                        .qk_nope = self.cfg.qk_nope_head_dim,
                        .qk_rope = self.cfg.qk_rope_head_dim,
                        .v_dim = self.cfg.v_head_dim,
                        .scale = attn_scale,
                        .is_ring = @intFromBool(!is_sp),
                        .ring_start = if (is_sp) 0 else pos_base,
                        .kv_is_int8 = @intFromBool(self.kv_i8),
                        .pad0 = if (is_sp) 0 else rc.kv_ring_cap[li],
                    };
                    const defer_lgate_post = (rc.weights.fitq2 != null and m <= 8 and !xray_r0);
                    if (m >= 16) {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.absorb_q_bm64n64, .{ (self.cfg.kv_lora_rank + 63) / 64, (m + 63) / 64, local_h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                    } else {
                        const kv_splits: u32 = (self.cfg.kv_lora_rank + 31) / 32;
                        try self.device.submitKernel(rc.q, rc.kernels.mla.absorb_q, .{ local_h * kv_splits, (m + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                    }
                    if (defer_lgate_post) {
                        const f2 = &rc.weights.fitq2.?;
                        const f2k = &rc.kernels.fitq2.?;
                        try hy_fitq2.submitProjQuant(self.device, rc.q, f2k, rc.kernels.dense.quant_a8_blk128_fast, rc.fitq2_proj_scratch, f2.layers[li].linear_gate, rc.h_norm.va, m, false);
                    }
                    if (xray_r0) { if (xray_sigs[7]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                    try self.submitMlaSparseAttn(rc, mla_a, pos_base);
                    if (defer_lgate_post) {
                        const f2 = &rc.weights.fitq2.?;
                        const f2k = &rc.kernels.fitq2.?;
                        try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, f2.layers[li].linear_gate, rc.h_norm.va, rc.attn_gate.va, m, true, true, false);
                        try hy_fitq2.submitProjUnrot(self.device, rc.q, f2k, rc.kernels.dense.unrot_out_fast, f2.layers[li].linear_gate, rc.attn_gate.va, m, true);
                    }
                    if (xray_r0) { if (xray_sigs[8]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                    var pg_a = mla_a;
                    pg_a.q_abs_va = rc.attn_read.va;
                    pg_a.out_va = rc.attn_out.va;
                    if (m >= 16) {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate_bm64n64, .{ (self.cfg.v_head_dim + 63) / 64, (m + 63) / 64, local_h }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                    } else if (m >= 2) {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate_m8, .{ (self.cfg.v_head_dim + 3) / 4, (m + 7) / 8, local_h }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                    } else {
                        try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate, .{ (self.cfg.v_head_dim + 3) / 4, m * local_h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                    }
                    if (xray_r0) { if (xray_sigs[9]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }

                    // o_proj (row-partial across TP heads).
                    if (rc.weights.fitq2) |*f2| {
                        const f2k = &rc.kernels.fitq2.?;
                        try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, f2.layers[li].o_proj, rc.attn_out.va, rc.proj_out.va, m, false, false, true);
                    } else if (lv.is_fp8_attn) {
                        try self.launchFp8Gemv(rc, lv.o_proj, lv.o_proj_scale, rc.attn_out.va, rc.proj_out.va, m, H, local_h * self.cfg.v_head_dim);
                    } else {
                        try self.launchBf16Gemv(rc, rc.attn_out.va, lv.o_proj, 0, rc.proj_out.va, m, H, local_h * self.cfg.v_head_dim, 0, 0, 0);
                    }
                    if (use_attn_graph or use_attn_post_graph) try self.endAndReplayGraphSeg(rc);
                    }
                }
            }
            if (self.prof_enabled) {
                try self.syncAll();
                pf_attn_comp += @intCast(util.common.nowNs() - pf_t0);
                pf_t0 = util.common.nowNs();
            }
            if (xray_this) { if (xray_sigs[10]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false }); }
            try self.allReduceF16(getProjOutVa, m_usize * H);
            if (xray_this) { if (xray_sigs[11]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false }); }
            if (self.prof_enabled) {
                try self.syncAll();
                pf_attn_ar += @intCast(util.common.nowNs() - pf_t0);
                pf_t0 = util.common.nowNs();
            }

            if (steer_active) {
                for (self.ranks, 0..) |*rc, ri| {
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .attn_out_pre_residual, li, m, rc.proj_out.va, true);
                    if (self.steer.?.plan.hook_point == .hc_fold_pre_engram) {
                        try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .hc_fold_pre_engram, li, m, rc.proj_out.va, true);
                    }
                }
            }

            for (self.ranks) |*rc| {
                const xray_r0_m = xray_this and (rc.dev_idx == self.ranks[0].dev_idx);
                const lv = &rc.weights.layers[li];
                const use_mlp_graph = !xray_r0_m and !steer_active and (m <= 8);
                const mlp_key = Hy41SegKey{ .m = m, .seg = @intCast(li * 3 + 1), .aux = rc.streams_parity, .is_full_ctx = 0 };
                const mlp_hit = if (use_mlp_graph) try self.beginGraphSeg(rc, mlp_key, 0, 0) else false;
                if (!mlp_hit) {
                    errdefer self.abortGraphSeg(rc);
                    const pa = hy_abi.Hix2Hy41IhcArgs{
                        .streams_va = rc.streams.va,
                        .fn_f32_va = lv.post_proj_norm,
                        .out_va = rc.proj_out.va,
                        .post_f32_va = rc.post_w.va,
                        .m_tokens = m,
                        .hidden = H,
                        .hc_mult = self.cfg.hc_mult,
                        .rms_eps = self.cfg.rms_norm_eps,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.ihc.rmsnorm_post_add, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pa), null);

                    // --- MLP sublayer ---
                    const ihc_m = hy_abi.Hix2Hy41IhcArgs{
                        .streams_va = rc.streams.va,
                        .fn_f32_va = lv.hc_mlp_fn,
                        .base_f32_va = lv.hc_mlp_base,
                        .scale_f32_va = lv.hc_mlp_scale,
                        .out_va = rc.h.va,
                        .post_f32_va = rc.post_w.va,
                        .m_tokens = m,
                        .hidden = H,
                        .hc_mult = self.cfg.hc_mult,
                        .rms_eps = self.cfg.rms_norm_eps,
                        .hc_eps = self.cfg.hc_eps,
                        .hc_magnitude = self.cfg.hc_magnitude,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.ihc.pre_mix, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ihc_m), null);
                    try self.launchRmsNorm(rc, rc.h.va, lv.post_attn_ln, rc.h_norm.va, m, H, self.cfg.rms_norm_eps);

                    if (self.cfg.layer_mlp[li] == .dense) {
                        const di = rc.weights.plan.local_dense_inter;
                        if (rc.weights.fitq2) |*f2| {
                            const f2k = &rc.kernels.fitq2.?;
                            const fl = &f2.layers[li];
                            try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, fl.dense_gate, rc.h_norm.va, rc.dense_g.va, m, false, false, true);
                            try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, fl.dense_up, rc.h_norm.va, rc.dense_u.va, m, (fl.dense_up.desc.k_cols == fl.dense_gate.desc.k_cols and fl.dense_up.desc.rot_in == fl.dense_gate.desc.rot_in and fl.dense_up.desc.sign_in_va == fl.dense_gate.desc.sign_in_va), false, true);
                            const sw_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dense_g.va, .w_va = rc.dense_u.va, .out_va = rc.dense_act.va, .m_tokens = m, .n_out = di };
                            try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (di + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_a), null);
                            try hy_fitq2.submitProjFast(self.device, rc.q, f2k, plain8FastKernels(rc), rc.fitq2_proj_scratch, fl.dense_down, rc.dense_act.va, rc.proj_out.va, m, false, false, true);
                        } else {
                            try self.launchBf16Gemv(rc, rc.h_norm.va, lv.dense_gate, 0, rc.dense_g.va, m, di, H, 0, 0, 0);
                            try self.launchBf16Gemv(rc, rc.h_norm.va, lv.dense_up, 0, rc.dense_u.va, m, di, H, 0, 0, 0);
                            const sw_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dense_g.va, .w_va = rc.dense_u.va, .out_va = rc.dense_act.va, .m_tokens = m, .n_out = di };
                            try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (di + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_a), null);
                            try self.launchBf16Gemv(rc, rc.dense_act.va, lv.dense_down, 0, rc.proj_out.va, m, H, di, 0, 0, 0);
                        }
                    } else {
                        const rdim = self.cfg.routed_expert_hidden_size;
                        const mid = self.cfg.moe_intermediate_size;
                        const tk = self.cfg.num_experts_per_tok;
                        if (rc.weights.fitq2) |*f2| {
                            const f2k = &rc.kernels.fitq2.?;
                            const fl = &f2.layers[li];
                            const shi = rc.weights.plan.local_shared_inter;
                            if (xray_r0_m) { if (xray_sigs[12]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                            const can_skip_g = (fl.shared_gate.desc.k_cols == fl.routed_down_proj.desc.k_cols and
                                fl.shared_gate.desc.rot_in == fl.routed_down_proj.desc.rot_in and
                                fl.shared_gate.desc.sign_in_va == fl.routed_down_proj.desc.sign_in_va);
                            const can_skip_u = (fl.shared_up.desc.k_cols == fl.routed_down_proj.desc.k_cols and
                                fl.shared_up.desc.rot_in == fl.routed_down_proj.desc.rot_in and
                                fl.shared_up.desc.sign_in_va == fl.routed_down_proj.desc.sign_in_va);
                            if (m <= 8 and !xray_r0_m and !self.prof_enabled and can_skip_g and can_skip_u) {
                                // Wave 2c-7/2c-11 overlapped MoE + shared + router schedule (disjoint buffers, zero extra quant).
                                const p8_moe = plain8FastKernels(rc);
                                try hy_fitq2.submitProjQuant(self.device, rc.q, f2k, rc.kernels.dense.quant_a8_blk128_fast, rc.fitq2_proj_scratch, fl.routed_down_proj, rc.h_norm.va, m, true);
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.routed_down_proj, rc.h_norm.va, rc.moe_lat.va, m, true, true, true);
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.shared_gate, rc.h_norm.va, rc.sh_g.va, m, true, true, false);
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.shared_up, rc.h_norm.va, rc.sh_u.va, m, true, true, false);
                                try self.launchBf16GemvOpts(rc, rc.h_norm.va, lv.router_w, 0, rc.router_logits_f32.va, m, self.cfg.n_routed_experts, H, 0, 0, 1, false);
                                try hy_fitq2.submitProjUnrot(self.device, rc.q, f2k, rc.kernels.dense.unrot_out_fast, fl.routed_down_proj, rc.moe_lat.va, m, true);
                                try hy_fitq2.submitProjUnrot(self.device, rc.q, f2k, rc.kernels.dense.unrot_out_fast, fl.shared_gate, rc.sh_g.va, m, false);
                                try hy_fitq2.submitProjUnrot(self.device, rc.q, f2k, rc.kernels.dense.unrot_out_fast, fl.shared_up, rc.sh_u.va, m, false);
                                const r_a = hy_abi.Hix2Hy41MoeRouterArgs{
                                    .x_va = rc.router_logits_f32.va,
                                    .w_bf16_va = 0,
                                    .bias_f32_va = lv.router_bias_f32,
                                    .out_idx_va = rc.topk_idx.va,
                                    .out_w_va = rc.topk_w.va,
                                    .m_tokens = m,
                                    .n_experts = self.cfg.n_routed_experts,
                                    .hidden = H,
                                    .top_k = tk,
                                    .scaling_factor = self.cfg.routed_scaling_factor,
                                    .norm_topk = @intFromBool(self.cfg.norm_topk_prob),
                                };
                                try self.device.submitKernelEx(rc.q, rc.kernels.i4.moe_router_topk16, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_a), null, .{ .flush_doorbell = false, .barrier = false });
                                const ssw = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.sh_g.va, .w_va = rc.sh_u.va, .out_va = rc.sh_act.va, .m_tokens = m, .n_out = shi };
                                try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (shi + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ssw), null);
                                const tile_bm = try hy_fitq2.submitMoeFitq2Prep(self.device, rc.q, f2k, rc.kernels.dense.quant_a8_blk128_fast, rc.kernels.moe_sort, rc.fitq2_moe_scratch, fl, rc.moe_lat.va, rc.topk_idx.va, m, tk, rdim, f2.packed_ep_mod, false);
                                try hy_fitq2.submitMoeFitq2BodyWithSharedDown(self.device, rc.q, f2k, rc.fitq2_moe_scratch, fl, rc.topk_idx.va, rc.topk_w.va, rc.moe_down_f32.va, m, tk, rdim, mid, self.cfg.swiglu_limit, f2.packed_ep_mod, tile_bm, rc.fitq2_proj_scratch, fl.shared_down, rc.sh_act.va, rc.sh_out.va, p8_moe);
                                if (hy_fitq2.canFuseUnrotAddFast(rc.kernels.dense.unrot_out_fast, fl.routed_up_proj, m)) {
                                    try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.routed_up_proj, rc.moe_down_f32.va, rc.moe_out.va, m, false, true, true);
                                    try hy_fitq2.submitUnrotAddFast(self.device, rc.q, rc.kernels.dense.unrot_out_fast, fl.routed_up_proj, rc.moe_out.va, rc.sh_out.va, rc.proj_out.va, m, .{ .flush_doorbell = false, .barrier = true });
                                } else {
                                    try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.routed_up_proj, rc.moe_down_f32.va, rc.moe_out.va, m, false, false, true);
                                    const add_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.moe_out.va, .w_va = rc.sh_out.va, .out_va = rc.proj_out.va, .m_tokens = m, .n_out = H };
                                    try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_a), null);
                                }
                            } else {
                                const p8_moe = plain8FastKernels(rc);
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.routed_down_proj, rc.h_norm.va, rc.moe_lat.va, m, false, false, true);
                                if (xray_r0_m) { if (xray_sigs[13]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.shared_gate, rc.h_norm.va, rc.sh_g.va, m, (fl.shared_gate.desc.k_cols == fl.routed_down_proj.desc.k_cols and fl.shared_gate.desc.rot_in == fl.routed_down_proj.desc.rot_in and fl.shared_gate.desc.sign_in_va == fl.routed_down_proj.desc.sign_in_va), false, true);
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.shared_up, rc.h_norm.va, rc.sh_u.va, m, (fl.shared_up.desc.k_cols == fl.routed_down_proj.desc.k_cols and fl.shared_up.desc.rot_in == fl.routed_down_proj.desc.rot_in and fl.shared_up.desc.sign_in_va == fl.routed_down_proj.desc.sign_in_va), false, true);
                                const ssw = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.sh_g.va, .w_va = rc.sh_u.va, .out_va = rc.sh_act.va, .m_tokens = m, .n_out = shi };
                                try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (shi + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ssw), null);
                                if (xray_r0_m) { if (xray_sigs[14]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                                try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.shared_down, rc.sh_act.va, rc.sh_out.va, m, false, false, true);
                                if (xray_r0_m) { if (xray_sigs[15]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                                try self.launchBf16Gemv(rc, rc.h_norm.va, lv.router_w, 0, rc.router_logits_f32.va, m, self.cfg.n_routed_experts, H, 0, 0, 1);
                                const r_a = hy_abi.Hix2Hy41MoeRouterArgs{
                                    .x_va = rc.router_logits_f32.va,
                                    .w_bf16_va = 0,
                                    .bias_f32_va = lv.router_bias_f32,
                                    .out_idx_va = rc.topk_idx.va,
                                    .out_w_va = rc.topk_w.va,
                                    .m_tokens = m,
                                    .n_experts = self.cfg.n_routed_experts,
                                    .hidden = H,
                                    .top_k = tk,
                                    .scaling_factor = self.cfg.routed_scaling_factor,
                                    .norm_topk = @intFromBool(self.cfg.norm_topk_prob),
                                };
                                try self.device.submitKernel(rc.q, rc.kernels.i4.moe_router_topk16, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_a), null);
                                if (xray_r0_m) { if (xray_sigs[16]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                                var pf_mt0: i128 = 0;
                                if (self.prof_enabled) {
                                    try self.device.submitBarrier(rc.q, &.{}, &rc.sig);
                                    try self.device.waitSignal(rc.q, &rc.sig, 60 * 1_000_000_000);
                                    pf_mt0 = util.common.nowNs();
                                }
                                try hy_fitq2.submitMoeFitq2(self.device, rc.q, f2k, p8_moe, rc.kernels.moe_sort, rc.fitq2_moe_scratch, fl, rc.moe_lat.va, rc.topk_idx.va, rc.topk_w.va, rc.moe_down_f32.va, m, tk, rdim, mid, self.cfg.swiglu_limit, f2.packed_ep_mod);
                                if (self.prof_enabled) {
                                    try self.device.submitBarrier(rc.q, &.{}, &rc.sig);
                                    try self.device.waitSignal(rc.q, &rc.sig, 60 * 1_000_000_000);
                                    pf_moe_routed += @intCast(util.common.nowNs() - pf_mt0);
                                }
                                if (xray_r0_m) { if (xray_sigs[17]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                                if (hy_fitq2.canFuseUnrotAddFast(rc.kernels.dense.unrot_out_fast, fl.routed_up_proj, m)) {
                                    try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.routed_up_proj, rc.moe_down_f32.va, rc.moe_out.va, m, false, true, true);
                                    try hy_fitq2.submitUnrotAddFast(self.device, rc.q, rc.kernels.dense.unrot_out_fast, fl.routed_up_proj, rc.moe_out.va, rc.sh_out.va, rc.proj_out.va, m, .{ .flush_doorbell = false, .barrier = true });
                                } else {
                                    try hy_fitq2.submitProjFast(self.device, rc.q, f2k, p8_moe, rc.fitq2_proj_scratch, fl.routed_up_proj, rc.moe_down_f32.va, rc.moe_out.va, m, false, false, true);
                                    const add_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.moe_out.va, .w_va = rc.sh_out.va, .out_va = rc.proj_out.va, .m_tokens = m, .n_out = H };
                                    try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_a), null);
                                }
                            }
                            if (xray_r0_m) { if (xray_sigs[18]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                        } else {
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.routed_down_proj, 0, rc.moe_lat.va, m, rdim, H, 0, 0, 0);
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.router_w, 0, rc.router_logits_f32.va, m, self.cfg.n_routed_experts, H, 0, 0, 1);
                        const r_a = hy_abi.Hix2Hy41MoeRouterArgs{
                            .x_va = rc.router_logits_f32.va,
                            .w_bf16_va = 0,
                            .bias_f32_va = lv.router_bias_f32,
                            .out_idx_va = rc.topk_idx.va,
                            .out_w_va = rc.topk_w.va,
                            .m_tokens = m,
                            .n_experts = self.cfg.n_routed_experts,
                            .hidden = H,
                            .top_k = tk,
                            .scaling_factor = self.cfg.routed_scaling_factor,
                            .norm_topk = @intFromBool(self.cfg.norm_topk_prob),
                        };
                        try self.device.submitKernel(rc.q, rc.kernels.i4.moe_router_topk16, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_a), null);
                        const e_cnt = rc.weights.plan.local_expert_count;
                        if (m >= 64 and e_cnt <= 512) {
                            const grp_a = hy_abi.Hix2Hy41I4G128Args{
                                .out_va = rc.moe_group_meta.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .m_tokens = m,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_group_local, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null);
                            const qx_a = hy_abi.Hix2Hy41I4G128Args{
                                .x_va = rc.moe_lat.va,
                                .out_va = rc.moe_xq.va,
                                .m_tokens = m,
                                .k_in = rdim,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.i4_quant_x_g128, .{ (((rdim + 127) / 128) + 7) / 8, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qx_a), null);
                            const gu_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_gate_up_packed,
                                .w_scale_bf16_va = lv.mlp_gate_up_scale,
                                .x_va = rc.moe_xq.va,
                                .out_va = rc.moe_guq.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.moe_group_meta.va,
                                .m_tokens = m,
                                .n_out = mid,
                                .k_in = rdim,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_gate_up_sdot4, .{ (mid + 63) / 64, e_cnt, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gu_a), null);
                            const dn_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_down_packed,
                                .w_scale_bf16_va = lv.mlp_down_scale,
                                .x_va = rc.moe_guq.va,
                                .out_va = rc.moe_down_slot_f32.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.moe_group_meta.va,
                                .m_tokens = m,
                                .n_out = rdim,
                                .k_in = mid,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_down_sdot4, .{ (rdim + 63) / 64, e_cnt, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn_a), null);
                            const rd_a = hy_abi.Hix2Hy41I4G128Args{
                                .x_va = rc.moe_down_slot_f32.va,
                                .out_va = rc.moe_down_f32.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.topk_w.va,
                                .m_tokens = m,
                                .n_out = rdim,
                                .k_in = mid,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_down_reduce, .{ (rdim + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rd_a), null);
                        } else {
                            const gu_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_gate_up_packed,
                                .w_scale_bf16_va = lv.mlp_gate_up_scale,
                                .x_va = rc.moe_lat.va,
                                .out_va = rc.moe_gu.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.topk_w.va,
                                .m_tokens = m,
                                .n_out = mid,
                                .k_in = rdim,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_gate_up_swiglu, .{ (mid + 3) / 4, m * tk, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gu_a), null);
                            const dn_a = hy_abi.Hix2Hy41I4G128Args{
                                .w_packed_va = lv.mlp_down_packed,
                                .w_scale_bf16_va = lv.mlp_down_scale,
                                .x_va = rc.moe_gu.va,
                                .out_va = rc.moe_down_f32.va,
                                .topk_idx_va = rc.topk_idx.va,
                                .topk_weight_va = rc.topk_w.va,
                                .m_tokens = m,
                                .n_out = rdim,
                                .k_in = mid,
                                .top_k = tk,
                                .ep_expert_start = rc.weights.plan.local_expert_start,
                                .ep_expert_count = e_cnt,
                            };
                            try self.device.submitKernel(rc.q, rc.kernels.i4.moe_down_accum, .{ (rdim + 3) / 4, m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dn_a), null);
                        }
                        // Linearity: sum_r(W_up * moe_down_r + sh_out_r) == W_up * sum_r(moe_down_r) + sum_r(sh_out_r).
                        // Eliminates all 41 allReduceF32(moe_down_f32) collectives and merges tail_seg into mlp_seg.
                        try self.launchBf16Gemv(rc, rc.moe_down_f32.va, lv.routed_up_proj, 0, rc.moe_out.va, m, H, self.cfg.routed_expert_hidden_size, 0, 0, 8);
                        const shi = rc.weights.plan.local_shared_inter;
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.shared_gate, 0, rc.sh_g.va, m, shi, H, 0, 0, 0);
                        try self.launchBf16Gemv(rc, rc.h_norm.va, lv.shared_up, 0, rc.sh_u.va, m, shi, H, 0, 0, 0);
                        const ssw = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.sh_g.va, .w_va = rc.sh_u.va, .out_va = rc.sh_act.va, .m_tokens = m, .n_out = shi };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (shi + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ssw), null);
                        try self.launchBf16Gemv(rc, rc.sh_act.va, lv.shared_down, 0, rc.sh_out.va, m, H, shi, 0, 0, 0);
                        const add_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.moe_out.va, .w_va = rc.sh_out.va, .out_va = rc.proj_out.va, .m_tokens = m, .n_out = H };
                        try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_a), null);
                        }
                    }
                    if (use_mlp_graph) try self.endAndReplayGraphSeg(rc);
                }
            }

            if (self.prof_enabled) {
                try self.syncAll();
                pf_mlp_dense += @intCast(util.common.nowNs() - pf_t0);
                pf_t0 = util.common.nowNs();
            }
            try self.allReduceF16(getProjOutVa, m_usize * H);
            if (xray_this) { if (xray_sigs[19]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false }); }
            if (self.prof_enabled) {
                try self.syncAll();
                pf_mlp_ar += @intCast(util.common.nowNs() - pf_t0);
                pf_t0 = util.common.nowNs();
            }

            for (self.ranks, 0..) |*rc, ri| {
                if (steer_active) {
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .ffn_out_pre_residual, li, m, rc.proj_out.va, true);
                }
                const lv = &rc.weights.layers[li];
                const pm = hy_abi.Hix2Hy41IhcArgs{
                    .streams_va = rc.streams.va,
                    .fn_f32_va = lv.post_mlp_norm,
                    .out_va = rc.proj_out.va,
                    .post_f32_va = rc.post_w.va,
                    .m_tokens = m,
                    .hidden = H,
                    .hc_mult = self.cfg.hc_mult,
                    .rms_eps = self.cfg.rms_norm_eps,
                };
                try self.device.submitKernel(rc.q, rc.kernels.ihc.rmsnorm_post_add, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pm), null);
                if (xray_this and ri == 0) { if (xray_sigs[20]) |*s| try self.device.submitBarrierEx(rc.q, &.{}, s, .{ .flush_doorbell = false }); }
                if (steer_active) {
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .residual_stream_post_layer, li, m, rc.streams.va, false);
                    try self.submitSteerSite(ri, rc, &steer_ctxs, &ap_ctxs, .hc_fold_pre_engram, li, m, rc.streams.va, false);
                }
            }
        }

        if (self.prof_enabled) {
            try self.syncAll();
            pf_head = util.common.nowNs();
        }
        // 4. Final hc_head collapse -> prenorm_h (also DFly2.1 fuse012 tap) -> model.norm -> TP lm_head -> argmax.
        const n_out_rows: u32 = @intCast(out_argmax.len);
        for (self.ranks) |*rc| {
            const use_head_graph = !steer_active and (m <= 8);
            const head_key = Hy41SegKey{
                .m = m,
                .seg = @intCast(hy_cfg.MAX_LAYERS * 3),
                .aux = (@as(u8, @intFromBool(save_prenorm_last)) << 5) | (@as(u8, rc.streams_parity) << 4) | @as(u8, @intCast(@min(n_out_rows, 15))),
                .is_full_ctx = 0,
            };
            const head_hit = if (use_head_graph) try self.beginGraphSeg(rc, head_key, 0, 0) else false;
            if (!head_hit) {
                errdefer self.abortGraphSeg(rc);
                const hc_a = hy_abi.Hix2Hy41IhcArgs{
                    .streams_va = rc.streams.va,
                    .fn_f32_va = rc.weights.hc_head_fn_va,
                    .base_f32_va = rc.weights.hc_head_base_va,
                    .scale_f32_va = rc.weights.hc_head_scale_va,
                    .out_va = rc.prenorm_h.va,
                    .m_tokens = m,
                    .hidden = H,
                    .hc_mult = self.cfg.hc_mult,
                    .rms_eps = self.cfg.rms_norm_eps,
                    .hc_eps = self.cfg.hc_eps,
                    .hc_magnitude = self.cfg.hc_magnitude,
                };
                try self.device.submitKernel(rc.q, rc.kernels.ihc.head_collapse, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&hc_a), null);
                // DFly2.1 hnorm consumes post-final_norm hidden state (matching Radiance hyv4flash.cpp:1476).
                const post_norm_va = if (save_prenorm_last) rc.last_prenorm_h.va else rc.h_norm.va;
                try self.launchRmsNorm(rc, rc.prenorm_h.va, rc.weights.final_norm_va, post_norm_va, m, H, self.cfg.rms_norm_eps);
                const lm_in_va = if (n_out_rows == 1) post_norm_va + @as(u64, m - 1) * H * 2 else post_norm_va;
                const lv_count = rc.weights.plan.local_vocab_count;
                const lv_start = rc.weights.plan.local_vocab_start;
                if (rc.weights.fitq2) |*f2| {
                    const f2k = &rc.kernels.fitq2.?;
                    try hy_fitq2.submitLmHeadF32(self.device, rc.q, f2k, rc.kernels.dense.quant_a8_blk128_fast, rc.fitq2_proj_scratch, f2.lm_head, lm_in_va, rc.logits_f32.va, n_out_rows);
                } else {
                    try self.launchBf16Gemv(rc, lm_in_va, rc.weights.lm_head_va, 0, rc.logits_f32.va, n_out_rows, lv_count, H, 0, lv_count, 1);
                }
                const am_a = hy_abi.Hix2Hy41ArgmaxArgs{
                    .logits_va = rc.logits_f32.va,
                    .out_val_va = rc.argmax_v.va,
                    .out_idx_va = rc.argmax_i.va,
                    .m_tokens = n_out_rows,
                    .n_vocab = lv_count,
                    .row_offset = lv_start,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.argmax_f32, .{ n_out_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_a), null);
                if (use_head_graph) try self.endAndReplayGraphSeg(rc);
            }
        }
        try self.syncAll();

        var best_vs: [hy_dfly.MAX_BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
        var best_is: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0);
        var host_vs: [hy_dfly.MAX_BLOCK_SIZE]f32 = @splat(-std.math.inf(f32));
        var host_is: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0xffffffff);
        const use_stack = (n_out_rows <= hy_dfly.MAX_BLOCK_SIZE);
        if (!use_stack) return error.InvalidArgmaxOutputLen;
        for (self.ranks) |*rc| {
            try self.device.copyD2H(std.mem.sliceAsBytes(host_vs[0..n_out_rows]), rc.scratch_arena.buf, rc.argmax_v.offset);
            try self.device.copyD2H(std.mem.sliceAsBytes(host_is[0..n_out_rows]), rc.scratch_arena.buf, rc.argmax_i.offset);
            for (0..n_out_rows) |r| {
                const rv = host_vs[r];
                const ri = host_is[r];
                if (!std.math.isNan(rv) and ri != 0xffffffff and (rv > best_vs[r] or (rv == best_vs[r] and ri < best_is[r]))) {
                    best_vs[r] = rv;
                    best_is[r] = ri;
                }
            }
        }
        for (0..n_out_rows) |r| {
            if (!std.math.isFinite(best_vs[r])) return error.NonFiniteLogits;
            out_argmax[r] = best_is[r];
        }
        if (self.prof_level == 2 and (xray_l10_armed or xray_l13_armed)) {
            const names = [_][]const u8{
                "ihc+ln", "qa+ln", "qb", "lgate", "kva+mrp+kvst", "idx", "absq", "mla", "pgate", "oproj",
                "attn_ar", "post+pre_m", "r_dn", "sh_gu+sw", "sh_dn", "rtr+tk", "moe", "r_up+add", "mlp_ar", "comb+post",
            };
            inline for (.{ .{ 10, "L10-SWA" }, .{ 13, "L13-SPR" } }) |pair| {
                const armed = if (pair[0] == 10) xray_l10_armed else xray_l13_armed;
                if (armed) {
                    const sigs = if (pair[0] == 10) &self.prof_ts_l10 else &self.prof_ts_l13;
                    std.debug.print("[hy41-xray] {s} m={d} pos={d} klen={d}:", .{ pair[1], m, pos_base, @min(pos_base + m, self.cfg.candidate_topk) });
                    var tot_us: f64 = 0;
                    for (0..names.len) |ki| {
                        const t0 = self.device.readSignalTs(&sigs[ki].?).end_ts;
                        const t1 = self.device.readSignalTs(&sigs[ki + 1].?).end_ts;
                        const us = if (t1 >= t0) @as(f64, @floatFromInt(t1 - t0)) / 100.0 else 0.0;
                        tot_us += us;
                        std.debug.print(" {s}={d:.1}us", .{ names[ki], us });
                    }
                    std.debug.print(" | TOT={d:.1}us\n", .{tot_us});
                }
            }
        }
        if (self.prof_enabled) {
            const h_dt: u64 = @intCast(util.common.nowNs() - pf_head);
            const moe_sum_avg = if (self.ranks.len > 0) pf_moe_routed / self.ranks.len else 0;
            const mlp_dense_only = pf_mlp_dense -| moe_sum_avg;
            self.prof_fwd_calls += 1;
            self.prof_fwd_m = m;
            self.prof_ns_engram += pf_eng;
            self.prof_ns_attn_comp += pf_attn_comp;
            self.prof_ns_attn_ar += pf_attn_ar;
            self.prof_ns_mlp_dense += mlp_dense_only;
            self.prof_ns_moe_routed += moe_sum_avg;
            self.prof_ns_mlp_ar += pf_mlp_ar;
            self.prof_ns_head += h_dt;
            if (m >= 64 or (self.prof_fwd_calls % 32 == 0)) {
                const div: f64 = @as(f64, @floatFromInt(if (m >= 64) @as(u64, 1) else 32)) * 1e6;
                std.debug.print("[hy41-prof] fwd m={d} eng={d:.2}ms attn={d:.2}ms attn_ar={d:.2}ms mlp_d={d:.2}ms moe={d:.2}ms mlp_ar={d:.2}ms head={d:.2}ms ghits={d} gmiss={d} eng_stall={d:.2}ms\n", .{
                    m,
                    @as(f64, @floatFromInt(if (m >= 64) pf_eng else self.prof_ns_engram)) / div,
                    @as(f64, @floatFromInt(if (m >= 64) pf_attn_comp else self.prof_ns_attn_comp)) / div,
                    @as(f64, @floatFromInt(if (m >= 64) pf_attn_ar else self.prof_ns_attn_ar)) / div,
                    @as(f64, @floatFromInt(if (m >= 64) mlp_dense_only else self.prof_ns_mlp_dense)) / div,
                    @as(f64, @floatFromInt(if (m >= 64) moe_sum_avg else self.prof_ns_moe_routed)) / div,
                    @as(f64, @floatFromInt(if (m >= 64) pf_mlp_ar else self.prof_ns_mlp_ar)) / div,
                    @as(f64, @floatFromInt(if (m >= 64) h_dt else self.prof_ns_head)) / div,
                    self.stats.graph_hits,
                    self.stats.graph_misses,
                    @as(f64, @floatFromInt(self.stats.engram_stall_ns)) / 1e6,
                });
                if (m < 64) {
                    self.prof_ns_engram = 0;
                    self.prof_ns_attn_comp = 0;
                    self.prof_ns_attn_ar = 0;
                    self.prof_ns_mlp_dense = 0;
                    self.prof_ns_moe_routed = 0;
                    self.prof_ns_mlp_ar = 0;
                    self.prof_ns_head = 0;
                }
            }
        }
        self.last_target_row = m - 1;
        self.updateKfdEvictedDelta();
    }

    /// DFly2.1 5-layer KV-Share + Index-Share speculative draft step (`sample_from_anchor=true`, 0 extra KV).
    /// When `dfly_state` is provided and confidence-head weights are loaded/enabled, evaluates the
    /// confidence head per slot and stops before emitting low-confidence draft tokens.
    /// Returns number of drafted tokens written into `out_draft` (`<= 7`).
    pub const DflyDraftSampleMeta = struct {
        max_q: [hy_dfly.MAX_SPEC_TOKENS]f32 = @splat(0),
        inv_sum_q: [hy_dfly.MAX_SPEC_TOKENS]f32 = @splat(0),
        q_prob: [hy_dfly.MAX_SPEC_TOKENS]f64 = @splat(1.0),
    };

    pub const DflySampleCfg = struct {
        temperature: f32,
        seed: u64,
        base_generated: usize,
        out_meta: *DflyDraftSampleMeta,
    };

    inline fn packF32Pair(lo: f32, hi: f32) u64 {
        return @as(u64, @as(u32, @bitCast(lo))) | (@as(u64, @as(u32, @bitCast(hi))) << 32);
    }

    pub fn draftDfly21(
        self: *Hy41Runtime,
        anchor_tok: u32,
        anchor_pos: u32,
        accepted_slot: u32,
        dfly_state: ?*const hy_dfly.Dfly21State,
        out_draft: []u32,
    ) !usize {
        return self.draftDfly21Impl(anchor_tok, anchor_pos, accepted_slot, dfly_state, out_draft, null);
    }

    pub fn draftDfly21Sampled(
        self: *Hy41Runtime,
        anchor_tok: u32,
        anchor_pos: u32,
        accepted_slot: u32,
        dfly_state: ?*const hy_dfly.Dfly21State,
        out_draft: []u32,
        sample_cfg: DflySampleCfg,
    ) !usize {
        return self.draftDfly21Impl(anchor_tok, anchor_pos, accepted_slot, dfly_state, out_draft, sample_cfg);
    }

    fn draftDfly21Impl(
        self: *Hy41Runtime,
        anchor_tok: u32,
        anchor_pos: u32,
        accepted_slot: u32,
        dfly_state: ?*const hy_dfly.Dfly21State,
        out_draft: []u32,
        sample_cfg: ?DflySampleCfg,
    ) !usize {
        if (!self.hasDfly21()) return 0;
        const max_spec = @min(out_draft.len, self.cfg.dfly.specTokensPerStep());
        if (anchor_pos >= self.max_seq_len) return 0;
        const n_spec: u32 = @intCast(@min(max_spec, self.max_seq_len - anchor_pos));
        if (n_spec == 0) return 0;
        const target_row = selectDflyTargetRow(accepted_slot, self.last_target_row);
        const use_conf = isDflyConfidenceGatingActive(
            self.cfg.dfly.enable_confidence_head,
            self.ranks[0].weights.dfly.conf_w,
            dfly_state,
        );
        const use_sampled_draft = (sample_cfg != null and !use_conf);

        const H: u32 = self.cfg.hidden_size;
        const qk_dim = self.cfg.qkHeadDim();
        const kv_stride = self.cfg.kvCacheDim();
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qk_dim)));
        const n_spec_usize: usize = n_spec;

        var block_ids: [hy_dfly.MAX_SPEC_TOKENS]u32 = @splat(self.cfg.dfly.mask_token_id);
        block_ids[0] = anchor_tok;
        for (0..n_spec_usize) |mi| {
            const p: i32 = @intCast(anchor_pos + @as(u32, @intCast(mi)));
            self.pos3d_host[0 * n_spec_usize + mi] = p;
            self.pos3d_host[1 * n_spec_usize + mi] = p;
            self.pos3d_host[2 * n_spec_usize + mi] = p;
        }

        var dp_t0: i128 = 0;
        var dp_emb: u64 = 0;
        var dp_topk: u64 = 0;
        var dp_lay: u64 = 0;
        var dp_head: u64 = 0;
        var dp_lc: u64 = 0;
        if (self.prof_enabled) {
            try self.syncAll();
            dp_t0 = util.common.nowNs();
        }
        const xray_dfly = (self.prof_level == 2 and !use_conf and (self.prof_xray_calls == 8 or (self.prof_xray_calls % 32 == 0)));
        if (xray_dfly) {
            if (self.prof_ts_dfly[0]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false });
        }
        // 1. Embed [anchor, mask, ...] with hc_mult=1 + TP all-reduce, then fuse012 into slots 0..2.
        for (self.ranks) |*rc| {
            try self.device.copyH2D(rc.scratch_arena.buf, rc.tok_ids.offset, std.mem.sliceAsBytes(block_ids[0..n_spec_usize]));
            try self.device.copyH2D(rc.scratch_arena.buf, rc.pos3d.offset, std.mem.sliceAsBytes(self.pos3d_host[0 .. 3 * n_spec_usize]));
            const ea = hy_abi.Hix2Hy41DenseArgs{
                .w_va = rc.weights.embed_tokens_va,
                .out_va = rc.dfly_blocks.va,
                .aux_va = rc.tok_ids.va,
                .m_tokens = n_spec,
                .n_out = rc.weights.plan.local_vocab_count,
                .k_in = H,
                .out_row_offset = rc.weights.plan.local_vocab_start,
                .aux_u32 = 1,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.embed_gather_bf16, .{ (H + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ea), null);
        }
        try self.allReduceF16(getDflyBlocksVa, n_spec_usize * H);

        for (self.ranks) |*rc| {
            // Save un-fused anchor embedding for LC slot s == 0 (skips embed_gather + AR).
            const cp_a = hy_abi.Hix2Hy41DenseArgs{
                .x_va = rc.dfly_blocks.va,
                .out_va = rc.dfly_prev_emb.va,
                .m_tokens = 1,
                .n_out = H,
                .flags = 2,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_a), null);
            const df = &rc.weights.dfly;
            const pre_va = rc.last_prenorm_h.va + @as(u64, target_row) * H * 2;
            try self.launchRmsNorm(rc, rc.dfly_blocks.va, df.enorm, rc.dfly_eh_in.va, 1, H, self.cfg.dfly.rms_norm_eps);
            try self.launchRmsNorm(rc, pre_va, df.hnorm, rc.dfly_eh_in.va + @as(u64, H) * 2, 1, H, self.cfg.dfly.rms_norm_eps);
            try self.launchBf16Gemv(rc, rc.dfly_eh_in.va, df.eh_proj, 0, rc.dfly_fused.va, 1, H, 2 * H, 0, 0, 0);
            const fa = hy_abi.Hix2Hy41DflyFuseArgs{
                .blocks_va = rc.dfly_blocks.va,
                .fused_va = rc.dfly_fused.va,
                .gate0_va = df.gate0,
                .gate1_va = df.gate1,
                .gate2_va = df.gate2,
                .batch_size = 1,
                .block_size = n_spec,
                .hidden = H,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dfly.fuse012, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fa), null);
        }

        if (self.prof_enabled) {
            try self.syncAll();
            dp_emb = @intCast(util.common.nowNs() - dp_t0);
            dp_t0 = util.common.nowNs();
        }
        if (xray_dfly) {
            if (self.prof_ts_dfly[1]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false });
        }
        // 2. Five dense FP8 layers aliasing target sparse KV + top-k indices (0 extra KV!).
        for (0..self.cfg.dfly.num_hidden_layers) |dl| {
            const tl: usize = self.cfg.dfly.target_kv_layers[dl];
            const tgt_klen: u32 = self.last_target_k_len[dl];
            const k_len_dfly: u32 = @min(tgt_klen + n_spec, @as(u32, @intCast(self.cfg.dfly.keyListCapacity())));
            const n_ctx: usize = @min(@as(usize, tgt_klen), @as(usize, self.cfg.dfly.target_index_topk));

            const dp_tk0: i128 = if (self.prof_enabled) util.common.nowNs() else 0;
            const stride_i32: u64 = if (self.last_target_idx_stride[dl] > 0) self.last_target_idx_stride[dl] else self.cfg.candidate_topk;
            for (self.ranks) |*rc| {
                const bi_a = hy_abi.Hix2Hy41DflyFuseArgs{
                    .blocks_va = rc.dfly_target_topk[dl].va + @as(u64, target_row) * stride_i32 * 4,
                    .out_va = rc.dfly_indices_i32[dl].va,
                    .batch_size = @intCast(n_ctx),
                    .block_size = k_len_dfly,
                    .hidden = anchor_pos,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dfly.build_indices, .{ (k_len_dfly + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&bi_a), null);
            }
            if (self.prof_enabled) dp_topk += @intCast(util.common.nowNs() - dp_tk0);

            for (self.ranks) |*rc| {
                const dv = &rc.weights.dfly.layers[dl];
                const local_h: u32 = rc.weights.plan.local_dfly_heads;

                try self.launchRmsNorm(rc, rc.dfly_blocks.va, dv.input_ln, rc.h_norm.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
                // Overlap disjoint q_a_proj || kv_a_proj (|| linear_gate when bf16) reading h_norm.
                try self.launchBf16Gemv(rc, rc.h_norm.va, dv.q_a_proj, 0, rc.q_lora.va, n_spec, self.cfg.q_lora_rank, H, 0, 0, 0);
                try self.launchBf16GemvOpts(rc, rc.h_norm.va, dv.kv_a_proj, 0, rc.kv_a_raw.va, n_spec, kv_stride, H, 0, 0, 0, false);
                if (rc.weights.dfly.is_bf16) {
                    try self.launchBf16GemvOpts(rc, rc.h_norm.va, dv.linear_gate, 0, rc.attn_gate.va, n_spec, local_h * self.cfg.v_head_dim, H, 0, 0, 0, false);
                }

                // Overlap disjoint q_a_ln || split_kv (both wait on the prior trio via barrier=true on q_a_ln).
                try self.launchRmsNorm(rc, rc.q_lora.va, dv.q_a_ln, rc.q_lora_norm.va, n_spec, self.cfg.q_lora_rank, self.cfg.dfly.rms_norm_eps);
                const sp_kv = hy_abi.Hix2Hy41DenseArgs{
                    .x_va = rc.kv_a_raw.va,
                    .out_va = rc.kv_lat.va,
                    .aux_va = rc.k_rope.va,
                    .m_tokens = n_spec,
                    .n_out = self.cfg.kv_lora_rank,
                    .k_in = self.cfg.qk_rope_head_dim,
                    .aux_u32 = 1,
                };
                try self.device.submitKernelEx(rc.q, rc.kernels.dense.split_pair_f16, .{ (kv_stride + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_kv), null, .{ .flush_doorbell = false, .barrier = false });

                // Overlap disjoint q_b_proj || kv_a_ln || mrope_k.
                if (rc.weights.dfly.is_bf16) {
                    try self.launchBf16Gemv(rc, rc.q_lora_norm.va, dv.q_b_proj, 0, rc.q_full.va, n_spec, local_h * qk_dim, self.cfg.q_lora_rank, 0, 0, 0);
                } else {
                    try self.launchFp8Gemv(rc, dv.q_b_proj, dv.q_b_scale, rc.q_lora_norm.va, rc.q_full.va, n_spec, local_h * qk_dim, self.cfg.q_lora_rank);
                    try self.launchFp8Gemv(rc, dv.linear_gate, dv.linear_gate_scale, rc.h_norm.va, rc.attn_gate.va, n_spec, local_h * self.cfg.v_head_dim, H);
                }
                try self.launchRmsNormOpts(rc, rc.kv_lat.va, dv.kv_a_ln, rc.kv_lat.va, n_spec, self.cfg.kv_lora_rank, self.cfg.dfly.rms_norm_eps, false);
                const mk = hy_abi.Hix2Hy41MropeArgs{
                    .x_va = rc.k_rope.va,
                    .pos3d_i32_va = rc.pos3d.va,
                    .inv_freq_f32_va = rc.inv_freq_sparse.va,
                    .m_tokens = n_spec,
                    .n_heads = 1,
                    .head_dim = self.cfg.qk_rope_head_dim,
                    .rope_dim = self.cfg.qk_rope_head_dim,
                    .sec_h = self.cfg.mrope_section[1],
                    .sec_w = self.cfg.mrope_section[2],
                };
                try self.device.submitKernelEx(rc.q, rc.kernels.mla.mrope_tail64, .{ n_spec, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mk), null, .{ .flush_doorbell = false, .barrier = false });

                // Overlap disjoint mrope_q || kv_store (write temporary draft KV into uncommitted slots).
                const mq = hy_abi.Hix2Hy41MropeArgs{
                    .x_va = rc.q_full.va,
                    .pos3d_i32_va = rc.pos3d.va,
                    .inv_freq_f32_va = rc.inv_freq_sparse.va,
                    .m_tokens = n_spec,
                    .n_heads = local_h,
                    .head_dim = qk_dim,
                    .rope_dim = self.cfg.qk_rope_head_dim,
                    .sec_h = self.cfg.mrope_section[1],
                    .sec_w = self.cfg.mrope_section[2],
                };
                try self.device.submitKernel(rc.q, rc.kernels.mla.mrope_tail64, .{ n_spec * local_h, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&mq), null);
                const kvs_a = hy_abi.Hix2Hy41KvStoreArgs{
                    .kv_in_va = rc.kv_lat.va,
                    .k_rope_va = rc.k_rope.va,
                    .cache_va = rc.kv_va[tl],
                    .scale_va = rc.kv_scale_va[tl],
                    .m_tokens = n_spec,
                    .slot_base = anchor_pos,
                    .kv_lora = self.cfg.kv_lora_rank,
                    .qk_rope = self.cfg.qk_rope_head_dim,
                    .ring_cap = 0,
                    .is_int8 = @intFromBool(self.kv_i8),
                };
                try self.device.submitKernelEx(rc.q, rc.kernels.dense.kv_store, .{ n_spec, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kvs_a), null, .{ .flush_doorbell = false, .barrier = false });

                const sp_q = hy_abi.Hix2Hy41DenseArgs{
                    .x_va = rc.q_full.va,
                    .out_va = rc.q_nope.va,
                    .aux_va = rc.q_rope.va,
                    .m_tokens = n_spec,
                    .n_out = self.cfg.qk_nope_head_dim,
                    .k_in = self.cfg.qk_rope_head_dim,
                    .aux_u32 = local_h,
                };
                try self.device.submitKernel(rc.q, rc.kernels.dense.split_pair_f16, .{ (qk_dim + 255) / 256, n_spec * local_h, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_q), null);

                const mla_a = hy_abi.Hix2Hy41MlaArgs{
                    .q_abs_va = rc.q_abs.va,
                    .q_nope_va = rc.q_nope.va,
                    .q_rope_va = rc.q_rope.va,
                    .kv_cache_va = rc.kv_va[tl],
                    .kv_b_va = dv.kv_b_proj,
                    .indices_i32_va = rc.dfly_indices_i32[dl].va,
                    .sink_f32_va = dv.learnable_sink_f32,
                    .gate_va = rc.attn_gate.va,
                    .out_va = rc.attn_read.va,
                    .kv_scale_va = rc.kv_scale_va[tl],
                    .m_tokens = n_spec,
                    .n_heads = local_h,
                    .k_len = k_len_dfly,
                    .kv_lora = self.cfg.kv_lora_rank,
                    .qk_nope = self.cfg.qk_nope_head_dim,
                    .qk_rope = self.cfg.qk_rope_head_dim,
                    .v_dim = self.cfg.v_head_dim,
                    .scale = attn_scale,
                    .is_ring = 0,
                    .kv_is_int8 = @intFromBool(self.kv_i8),
                };
                const kv_splits: u32 = (self.cfg.kv_lora_rank + 31) / 32;
                try self.device.submitKernel(rc.q, rc.kernels.mla.absorb_q, .{ local_h * kv_splits, (n_spec + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mla_a), null);
                try self.submitMlaSparseAttn(rc, mla_a, anchor_pos);
                var pg_a = mla_a;
                pg_a.q_abs_va = rc.attn_read.va;
                pg_a.out_va = rc.attn_out.va;
                if (n_spec >= 2) {
                    try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate_m8, .{ (self.cfg.v_head_dim + 3) / 4, (n_spec + 7) / 8, local_h }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                } else {
                    try self.device.submitKernel(rc.q, rc.kernels.mla.proj_gate, .{ (self.cfg.v_head_dim + 3) / 4, n_spec * local_h, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pg_a), null);
                }
                if (rc.weights.dfly.is_bf16) {
                    try self.launchBf16Gemv(rc, rc.attn_out.va, dv.o_proj, 0, rc.proj_out.va, n_spec, H, local_h * self.cfg.v_head_dim, 0, 0, 0);
                } else {
                    try self.launchFp8Gemv(rc, dv.o_proj, dv.o_proj_scale, rc.attn_out.va, rc.proj_out.va, n_spec, H, local_h * self.cfg.v_head_dim);
                }
            }
            try self.allReduceF16(getProjOutVa, n_spec_usize * H);

            for (self.ranks) |*rc| {
                const dv = &rc.weights.dfly.layers[dl];
                try self.launchRmsNorm(rc, rc.proj_out.va, dv.post_proj_norm, rc.proj_norm.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
                const add_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_blocks.va, .w_va = rc.proj_norm.va, .out_va = rc.dfly_blocks.va, .m_tokens = n_spec, .n_out = H };
                try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_a), null);

                try self.launchRmsNorm(rc, rc.dfly_blocks.va, dv.post_attn_ln, rc.h_norm.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
                const di = rc.weights.plan.local_dfly_inter;
                if (rc.weights.dfly.is_bf16) {
                    try self.launchBf16Gemv(rc, rc.h_norm.va, dv.mlp_gate, 0, rc.dfly_mlp_g.va, n_spec, di, H, 0, 0, 0);
                    try self.launchBf16GemvOpts(rc, rc.h_norm.va, dv.mlp_up, 0, rc.dfly_mlp_u.va, n_spec, di, H, 0, 0, 0, false);
                } else {
                    try self.launchFp8Gemv(rc, dv.mlp_gate, dv.mlp_gate_scale, rc.h_norm.va, rc.dfly_mlp_g.va, n_spec, di, H);
                    try self.launchFp8Gemv(rc, dv.mlp_up, dv.mlp_up_scale, rc.h_norm.va, rc.dfly_mlp_u.va, n_spec, di, H);
                }
                const sw_a = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_mlp_g.va, .w_va = rc.dfly_mlp_u.va, .out_va = rc.dfly_mlp_act.va, .m_tokens = n_spec, .n_out = di };
                try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (di + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_a), null);
                if (rc.weights.dfly.is_bf16) {
                    try self.launchBf16Gemv(rc, rc.dfly_mlp_act.va, dv.mlp_down, 0, rc.proj_out.va, n_spec, H, di, 0, 0, 0);
                } else {
                    try self.launchFp8Gemv(rc, dv.mlp_down, dv.mlp_down_scale, rc.dfly_mlp_act.va, rc.proj_out.va, n_spec, H, di);
                }
            }
            try self.allReduceF16(getProjOutVa, n_spec_usize * H);

            for (self.ranks) |*rc| {
                const add_m = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_blocks.va, .w_va = rc.proj_out.va, .out_va = rc.dfly_blocks.va, .m_tokens = n_spec, .n_out = H };
                try self.device.submitKernel(rc.q, rc.kernels.dense.add_f16, .{ (H + 255) / 256, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&add_m), null);
            }
        }

        if (self.prof_enabled) {
            try self.syncAll();
            dp_lay = @as(u64, @intCast(util.common.nowNs() - dp_t0)) -| dp_topk;
            dp_t0 = util.common.nowNs();
        }
        if (xray_dfly) {
            if (self.prof_ts_dfly[2]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false });
        }
        // 3. Final norm + batched FP8 private lm_head across all draft slots (out_stride = full vocab).
        for (self.ranks) |*rc| {
            const df = &rc.weights.dfly;
            try self.launchRmsNorm(rc, rc.dfly_blocks.va, df.final_norm, rc.dfly_blocks.va, n_spec, H, self.cfg.dfly.rms_norm_eps);
            if (df.is_bf16 and df.lm_head_fp8 == 0) {
                const f2 = &rc.weights.fitq2.?;
                const f2k = &rc.kernels.fitq2.?;
                try hy_fitq2.submitLmHeadF32Strided(
                    self.device,
                    rc.q,
                    f2k,
                    rc.kernels.dense.quant_a8_blk128_fast,
                    rc.fitq2_proj_scratch,
                    f2.lm_head,
                    rc.dfly_blocks.va,
                    rc.dfly_draft_logits_f32.va,
                    n_spec,
                    rc.weights.plan.local_vocab_count,
                );
            } else {
                const lh_a = hy_dfly.makeDflyLmHeadArgs(
                    df.lm_head_fp8,
                    df.lm_head_scale,
                    rc.dfly_blocks.va,
                    rc.dfly_draft_logits_f32.va,
                    n_spec,
                    rc.weights.plan.local_vocab_count,
                    H,
                    0,
                    rc.weights.plan.local_vocab_count,
                    true,
                    false,
                );
                if (n_spec >= 2) {
                    try self.device.submitKernel(rc.q, rc.kernels.fp8.gemm, .{ (rc.weights.plan.local_vocab_count + 3) / 4, (n_spec + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&lh_a), null);
                } else {
                    try self.device.submitKernel(rc.q, rc.kernels.fp8.lmhead, .{ (rc.weights.plan.local_vocab_count + 7) / 8, n_spec, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&lh_a), null);
                }
            }
        }

        if (self.prof_enabled) {
            try self.syncAll();
            dp_head = @intCast(util.common.nowNs() - dp_t0);
            dp_t0 = util.common.nowNs();
        }
        if (xray_dfly) {
            if (self.prof_ts_dfly[3]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false });
        }
        // 4. Sequential logit_correction + slot_scale[s] + global TP argmax for slots 0..n_spec-1.
        // When !use_conf (default), all n_spec rounds run strictly on GPU with ONE syncAll + D2H at the end.
        var previous: u32 = anchor_tok;
        const lc_inter = self.cfg.dfly.logit_correction_intermediate_size;
        const lc_rank = self.cfg.dfly.logit_correction_rank;
        const tp_lc_shard = (self.ranks.len > 1 and (lc_inter % self.ranks.len == 0));
        const local_lc_inter: u32 = if (tp_lc_shard) lc_inter / @as(u32, @intCast(self.ranks.len)) else lc_inter;
        for (0..n_spec_usize) |s| {
            // Slot s == 0 reuses the raw anchor embedding copied into dfly_prev_emb before fuse012.
            if (s > 0) {
                if (use_conf or use_sampled_draft) {
                    const prev_arr: [1]u32 = .{previous};
                    for (self.ranks) |*rc| {
                        try self.device.copyH2D(rc.scratch_arena.buf, rc.dfly_prev_tok.offset, std.mem.sliceAsBytes(&prev_arr));
                    }
                }
                for (self.ranks) |*rc| {
                    const ea = hy_abi.Hix2Hy41DenseArgs{
                        .w_va = rc.weights.embed_tokens_va,
                        .out_va = rc.dfly_prev_emb.va,
                        .aux_va = rc.dfly_prev_tok.va,
                        .m_tokens = 1,
                        .n_out = rc.weights.plan.local_vocab_count,
                        .k_in = H,
                        .out_row_offset = rc.weights.plan.local_vocab_start,
                        .aux_u32 = 1,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dense.embed_gather_bf16, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ea), null);
                }
                try self.allReduceF16(getDflyPrevEmbVa, H);
            }

            // Stage 1: norms + TP-sharded BF16 gate/up/down -> partial dfly_lc_low[128].
            const is_bf16_lc = self.ranks[0].weights.dfly.is_bf16;
            for (self.ranks) |*rc| {
                const df = &rc.weights.dfly;
                const slot_h_va = rc.dfly_blocks.va + @as(u64, s) * H * 2;
                try self.launchRmsNorm(rc, slot_h_va, df.lc_hidden_norm, rc.dfly_lc_h.va, 1, H, self.cfg.dfly.rms_norm_eps);
                try self.launchRmsNormOpts(rc, rc.dfly_prev_emb.va, df.lc_embed_norm, rc.dfly_lc_e.va, 1, H, self.cfg.dfly.rms_norm_eps, false);
                if (is_bf16_lc) {
                    try self.launchBf16Gemv(rc, rc.dfly_lc_he.va, df.lc_gate_bf16, 0, rc.dfly_mlp_g.va, 1, local_lc_inter, 2 * H, 0, 0, 0);
                    try self.launchBf16GemvOpts(rc, rc.dfly_lc_he.va, df.lc_up_bf16, 0, rc.dfly_mlp_u.va, 1, local_lc_inter, 2 * H, 0, 0, 0, false);
                    const lc_sw = hy_abi.Hix2Hy41DenseArgs{ .x_va = rc.dfly_mlp_g.va, .w_va = rc.dfly_mlp_u.va, .out_va = rc.dfly_lc_mid.va, .m_tokens = 1, .n_out = local_lc_inter };
                    try self.device.submitKernel(rc.q, rc.kernels.dense.swiglu_plain, .{ (local_lc_inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&lc_sw), null);
                    try self.launchBf16Gemv(rc, rc.dfly_lc_mid.va, df.lc_down_bf16, 0, rc.dfly_lc_low.va, 1, lc_rank, local_lc_inter, 0, 0, 0);
                } else {
                    const gu_a = hy_abi.Hix2Hy41DflyLcArgs{
                        .w_packed_va = df.lc_gate_up_packed,
                        .w_scale_bf16_va = df.lc_gate_up_scale,
                        .h_va = rc.dfly_lc_h.va,
                        .e_va = rc.dfly_lc_e.va,
                        .low_va = rc.dfly_lc_mid.va,
                        .batch_size = 1,
                        .in_dim = 2 * H,
                        .out_dim = lc_inter,
                        .rank = lc_rank,
                        .slot_id = @intCast(s),
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dfly.lc_swiglu_i4, .{ (lc_inter + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gu_a), null);
                    const dn_a = hy_abi.Hix2Hy41I4G128Args{
                        .w_packed_va = df.lc_down_packed,
                        .w_scale_bf16_va = df.lc_down_scale,
                        .x_va = rc.dfly_lc_mid.va,
                        .out_va = rc.dfly_lc_low.va,
                        .m_tokens = 1,
                        .n_out = lc_rank,
                        .k_in = lc_inter,
                        .top_k = 1,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.i4.gemv, .{ (lc_rank + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dn_a), null);
                }
            }
            if (is_bf16_lc and tp_lc_shard) {
                try self.allReduceF16(getDflyLcLowVa, lc_rank);
            }

            // Stage 2: vocab-sharded lc_out + local argmax -> dfly_top1_pair (val: f32 @ +0, idx: u32 @ +4).
            for (self.ranks) |*rc| {
                const df = &rc.weights.dfly;
                const lv_count = rc.weights.plan.local_vocab_count;
                const lv_start = rc.weights.plan.local_vocab_start;
                const slot_logits_va = rc.dfly_draft_logits_f32.va + @as(u64, s) * lv_count * 4;
                if (is_bf16_lc) {
                    const out_a = hy_abi.Hix2Hy41DflyLcArgs{
                        .w_packed_va = df.lc_out_bf16,
                        .low_va = rc.dfly_lc_low.va,
                        .logits_va = slot_logits_va,
                        .slot_scale_va = df.lc_slot_scale,
                        .batch_size = 1,
                        .in_dim = lc_rank,
                        .out_dim = lv_count,
                        .rank = lc_rank,
                        .out_row_offset = 0,
                        .slot_id = @intCast(s),
                        .out_stride = lv_count,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dfly.lc_add_logits_bf16, .{ (lv_count + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&out_a), null);
                } else {
                    const out_a = hy_abi.Hix2Hy41DflyLcArgs{
                        .w_packed_va = df.lc_out_packed,
                        .w_scale_bf16_va = df.lc_out_scale,
                        .low_va = rc.dfly_lc_low.va,
                        .logits_va = slot_logits_va,
                        .slot_scale_va = df.lc_slot_scale,
                        .batch_size = 1,
                        .in_dim = lc_rank,
                        .out_dim = lv_count,
                        .rank = lc_rank,
                        .out_row_offset = 0,
                        .slot_id = @intCast(s),
                        .out_stride = lv_count,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dfly.lc_add_logits_i4, .{ (lv_count + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&out_a), null);
                }
                if (use_sampled_draft) {
                    const inv_t: f32 = 1.0 / sample_cfg.?.temperature;
                    const st_a = hy_abi.Hix2Hy41DflyFuseArgs{
                        .blocks_va = slot_logits_va,
                        .fused_va = 0,
                        .out_va = rc.sample_stats.va,
                        .batch_size = lv_count,
                        .block_size = lv_start,
                        .hidden = 1,
                        .bias_f32 = inv_t,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dfly.softmax_stats_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&st_a), null);
                } else {
                    const am_a = hy_abi.Hix2Hy41ArgmaxArgs{
                        .logits_va = slot_logits_va,
                        .out_val_va = rc.dfly_argmax_v.va,
                        .out_idx_va = rc.dfly_argmax_i.va,
                        .m_tokens = 1,
                        .n_vocab = lv_count,
                        .row_offset = lv_start,
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dense.argmax_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_a), null);
                }
            }

            if (use_sampled_draft) {
                const scfg = sample_cfg.?;
                const inv_t: f32 = 1.0 / scfg.temperature;
                try self.syncAll();
                var stats_buf: [16][4]f32 = undefined;
                for (self.ranks, 0..) |*rc, ri| {
                    try self.device.copyD2H(std.mem.asBytes(&stats_buf[ri]), rc.scratch_arena.buf, rc.sample_stats.offset);
                }
                const comb = combineRankSoftmaxStats(stats_buf[0..self.ranks.len], inv_t);
                if (!std.math.isFinite(comb.max_g) or comb.sum_g <= 0.0) return error.NonFiniteLogits;
                const u_draft = util.sampling.randU01FromSeed(scfg.seed ^ 0x9E3779B97F4A7C15, (scfg.base_generated + s) * 2);
                const pick = pickResidualRankAndTarget(stats_buf[0..self.ranks.len], inv_t, false, u_draft);
                const wrc = &self.ranks[pick.rank_idx];
                const lv_count = wrc.weights.plan.local_vocab_count;
                const lv_start = wrc.weights.plan.local_vocab_start;
                const cdf_a = hy_abi.Hix2Hy41DflyFuseArgs{
                    .blocks_va = wrc.dfly_draft_logits_f32.va + @as(u64, s) * lv_count * 4,
                    .fused_va = wrc.sample_logit_out.va,
                    .gate0_va = packF32Pair(pick.local_max, pick.target_sum_local),
                    .out_va = wrc.sample_draft_toks.va,
                    .batch_size = lv_count,
                    .block_size = lv_start,
                    .hidden = 0xffffffff,
                    .bias_f32 = inv_t,
                };
                try self.device.submitKernel(wrc.q, wrc.kernels.dfly.sample_cdf_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cdf_a), null);
                try self.device.submitBarrier(wrc.q, &.{}, &wrc.sig);
                try self.device.waitSignal(wrc.q, &wrc.sig, 60 * 1_000_000_000);
                var tok: u32 = 0;
                var dlogit: f32 = -std.math.inf(f32);
                try self.device.copyD2H(std.mem.asBytes(&tok), wrc.scratch_arena.buf, wrc.sample_draft_toks.offset);
                try self.device.copyD2H(std.mem.asBytes(&dlogit), wrc.scratch_arena.buf, wrc.sample_logit_out.offset);
                const q_p: f64 = if (std.math.isFinite(dlogit))
                    @exp((@as(f64, @floatCast(dlogit)) - comb.max_g) * @as(f64, @floatCast(inv_t))) / comb.sum_g
                else
                    0.0;
                scfg.out_meta.max_q[s] = @floatCast(comb.max_g);
                scfg.out_meta.inv_sum_q[s] = @floatCast(1.0 / comb.sum_g);
                scfg.out_meta.q_prob[s] = q_p;
                out_draft[s] = tok;
                previous = tok;
            } else if (!use_conf) {
                if (self.ranks.len > 1) {
                    for (self.ranks, 0..) |*rc, ri| {
                        self.ar_in_vas[ri] = rc.dfly_top1_pair.va;
                        self.ar_out_vas[ri] = rc.dfly_top1_gathered.va;
                    }
                    // 8 u16 elems = 16 B (uint4 aligned raw bitwise copy in hix2_p2p_allgather_f16).
                    try self.tp_group.allGatherF16Async(
                        self.ar_in_vas[0..self.ranks.len],
                        self.ar_out_vas[0..self.ranks.len],
                        8,
                        self.ar_queues[0..self.ranks.len],
                    );
                }
                for (self.ranks) |*rc| {
                    const pt_a = hy_abi.Hix2Hy41DflyFuseArgs{
                        .blocks_va = if (self.ranks.len > 1) rc.dfly_top1_gathered.va else rc.dfly_top1_pair.va,
                        .fused_va = rc.dfly_draft_tokens.va,
                        .gate0_va = rc.dfly_draft_vals.va,
                        .out_va = rc.dfly_prev_tok.va,
                        .batch_size = @intCast(self.ranks.len),
                        .block_size = @intCast(s),
                    };
                    try self.device.submitKernel(rc.q, rc.kernels.dfly.pick_top1, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&pt_a), null);
                }
            } else {
                const r0 = &self.ranks[0];
                const use_lc = self.cfg.dfly.confidence_head_with_lc;
                const conf_a = hy_abi.Hix2Hy41DflyFuseArgs{
                    .blocks_va = r0.dfly_blocks.va + @as(u64, s) * H * 2,
                    .fused_va = if (use_lc) r0.dfly_lc_low.va else 0,
                    .gate0_va = r0.weights.dfly.conf_w,
                    .out_va = r0.dfly_conf_logit.va,
                    .batch_size = 1,
                    .block_size = if (use_lc) lc_rank else 0,
                    .hidden = H,
                    .bias_f32 = r0.weights.dfly.conf_bias_f32,
                };
                try self.device.submitKernel(r0.q, r0.kernels.dfly.confidence, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&conf_a), null);
                try self.syncAll();

                var best_v: f32 = -std.math.inf(f32);
                var best_i: u32 = 0;
                for (self.ranks) |*rc| {
                    var rv: f32 = -std.math.inf(f32);
                    var ri: u32 = 0xffffffff;
                    try self.device.copyD2H(std.mem.asBytes(&rv), rc.scratch_arena.buf, rc.dfly_argmax_v.offset);
                    try self.device.copyD2H(std.mem.asBytes(&ri), rc.scratch_arena.buf, rc.dfly_argmax_i.offset);
                    if (!std.math.isNan(rv) and ri != 0xffffffff and (rv > best_v or (rv == best_v and ri < best_i))) {
                        best_v = rv;
                        best_i = ri;
                    }
                }
                if (!std.math.isFinite(best_v)) return error.NonFiniteLogits;
                var conf_logit: f32 = std.math.nan(f32);
                try self.device.copyD2H(std.mem.asBytes(&conf_logit), r0.scratch_arena.buf, r0.dfly_conf_logit.offset);
                if (shouldStopDraftOnConfidence(dfly_state, conf_logit)) {
                    return s;
                }
                out_draft[s] = best_i;
                previous = best_i;
            }
        }
        if (!use_conf and !use_sampled_draft) {
            if (xray_dfly) {
                if (self.prof_ts_dfly[4]) |*s| try self.device.submitBarrierEx(self.ranks[0].q, &.{}, s, .{ .flush_doorbell = false });
            }
            try self.syncAll();
            if (xray_dfly) {
                const t0 = self.device.readSignalTs(&self.prof_ts_dfly[0].?).end_ts;
                const t1 = self.device.readSignalTs(&self.prof_ts_dfly[1].?).end_ts;
                const t2 = self.device.readSignalTs(&self.prof_ts_dfly[2].?).end_ts;
                const t3 = self.device.readSignalTs(&self.prof_ts_dfly[3].?).end_ts;
                const t4 = self.device.readSignalTs(&self.prof_ts_dfly[4].?).end_ts;
                const emb_us = if (t1 >= t0) @as(f64, @floatFromInt(t1 - t0)) / 100.0 else 0.0;
                const lay_us = if (t2 >= t1) @as(f64, @floatFromInt(t2 - t1)) / 100.0 else 0.0;
                const head_us = if (t3 >= t2) @as(f64, @floatFromInt(t3 - t2)) / 100.0 else 0.0;
                const lc_us = if (t4 >= t3) @as(f64, @floatFromInt(t4 - t3)) / 100.0 else 0.0;
                std.debug.print("[hy41-xray] DFLY n={d}: emb={d:.1}us lay5={d:.1}us head={d:.1}us lc={d:.1}us | TOT={d:.1}us\n", .{
                    n_spec, emb_us, lay_us, head_us, lc_us, emb_us + lay_us + head_us + lc_us,
                });
            }
            const r0 = &self.ranks[0];
            var vals_buf: [hy_dfly.MAX_SPEC_TOKENS]f32 = @splat(0);
            try self.device.copyD2H(std.mem.sliceAsBytes(out_draft[0..n_spec_usize]), r0.scratch_arena.buf, r0.dfly_draft_tokens.offset);
            try self.device.copyD2H(std.mem.sliceAsBytes(vals_buf[0..n_spec_usize]), r0.scratch_arena.buf, r0.dfly_draft_vals.offset);
            for (0..n_spec_usize) |si| {
                if (!std.math.isFinite(vals_buf[si]) or out_draft[si] == 0xffffffff) return error.NonFiniteLogits;
            }
        }
        if (self.prof_enabled) {
            dp_lc = @intCast(util.common.nowNs() - dp_t0);
            self.prof_draft_calls += 1;
            self.prof_ns_dr_embed += dp_emb;
            self.prof_ns_dr_topk += dp_topk;
            self.prof_ns_dr_layers += dp_lay;
            self.prof_ns_dr_head += dp_head;
            self.prof_ns_dr_lc += dp_lc;
            if (self.prof_draft_calls % 32 == 0) {
                const div: f64 = 32.0 * 1e6;
                std.debug.print("[hy41-prof] draft n={d} emb={d:.2}ms topk_sync={d:.2}ms layers={d:.2}ms lm_head={d:.2}ms lc7={d:.2}ms tot={d:.2}ms\n", .{
                    n_spec,
                    @as(f64, @floatFromInt(self.prof_ns_dr_embed)) / div,
                    @as(f64, @floatFromInt(self.prof_ns_dr_topk)) / div,
                    @as(f64, @floatFromInt(self.prof_ns_dr_layers)) / div,
                    @as(f64, @floatFromInt(self.prof_ns_dr_head)) / div,
                    @as(f64, @floatFromInt(self.prof_ns_dr_lc)) / div,
                    @as(f64, @floatFromInt(self.prof_ns_dr_embed + self.prof_ns_dr_topk + self.prof_ns_dr_layers + self.prof_ns_dr_head + self.prof_ns_dr_lc)) / div,
                });
                self.prof_ns_dr_embed = 0;
                self.prof_ns_dr_topk = 0;
                self.prof_ns_dr_layers = 0;
                self.prof_ns_dr_head = 0;
                self.prof_ns_dr_lc = 0;
            }
        }
        return n_spec_usize;
    }
    pub const CombinedSoftmaxStats = struct {
        max_g: f64,
        sum_g: f64,
        p_draft_raw: f64,
        p_draft: f64,
    };

    pub const ResidualTarget = struct {
        rank_idx: usize,
        local_max: f32,
        target_sum_local: f32,
    };

    /// Pure-Zig combination of per-rank softmax statistics (`{local_max, local_sum_exp, local_draft_logit, 0}`).
    pub fn combineRankSoftmaxStats(stats: []const [4]f32, inv_temp: f32) CombinedSoftmaxStats {
        const inv_t: f64 = @floatCast(inv_temp);
        var max_g: f64 = -std.math.inf(f64);
        var d_g: f64 = -std.math.inf(f64);
        for (stats) |st| {
            const mr: f64 = @floatCast(st[0]);
            if (!std.math.isNan(mr) and mr > max_g) max_g = mr;
            const dr: f64 = @floatCast(st[2]);
            if (!std.math.isNan(dr) and dr > d_g) d_g = dr;
        }
        if (!std.math.isFinite(max_g)) {
            return .{ .max_g = max_g, .sum_g = 0.0, .p_draft_raw = 0.0, .p_draft = 0.0 };
        }
        var sum_g: f64 = 0.0;
        for (stats) |st| {
            const mr: f64 = @floatCast(st[0]);
            const sr: f64 = @floatCast(st[1]);
            if (std.math.isFinite(mr) and std.math.isFinite(sr) and sr > 0.0) {
                sum_g += sr * @exp((mr - max_g) * inv_t);
            }
        }
        const p_draft_raw: f64 = if (std.math.isFinite(d_g)) @exp((d_g - max_g) * inv_t) else 0.0;
        const p_draft: f64 = if (sum_g > 0.0 and std.math.isFinite(sum_g))
            @min(@max(p_draft_raw / sum_g, 0.0), 1.0)
        else
            0.0;
        return .{ .max_g = max_g, .sum_g = sum_g, .p_draft_raw = p_draft_raw, .p_draft = p_draft };
    }

    /// Selects the TP rank and local CDF target sum for exact softmax (or draft-excluded residual) sampling.
    pub fn pickResidualRankAndTarget(
        stats: []const [4]f32,
        inv_temp: f32,
        exclude_draft: bool,
        u_res: f64,
    ) ResidualTarget {
        const comb = combineRankSoftmaxStats(stats, inv_temp);
        const inv_t: f64 = @floatCast(inv_temp);
        const u_clamped = @min(@max(u_res, 0.0), 1.0 - 1e-12);
        var w_excl: [16]f64 = @splat(0.0);
        const n = stats.len;
        std.debug.assert(n > 0 and n <= w_excl.len);
        var sum_excl: f64 = 0.0;
        var best_r: usize = 0;
        var best_w: f64 = -1.0;
        for (stats, 0..) |st, r| {
            const mr: f64 = @floatCast(st[0]);
            const sr: f64 = @floatCast(st[1]);
            const dr: f64 = @floatCast(st[2]);
            var wr: f64 = 0.0;
            if (std.math.isFinite(mr) and std.math.isFinite(sr) and sr > 0.0 and std.math.isFinite(comb.max_g)) {
                wr = sr * @exp((mr - comb.max_g) * inv_t);
            }
            if (exclude_draft and std.math.isFinite(dr)) {
                const sub = @exp((dr - comb.max_g) * inv_t);
                wr = @max(0.0, wr - sub);
            }
            w_excl[r] = wr;
            sum_excl += wr;
            if (wr > best_w) {
                best_w = wr;
                best_r = r;
            }
        }
        if (sum_excl <= 0.0 or !std.math.isFinite(sum_excl)) {
            return .{ .rank_idx = best_r, .local_max = stats[best_r][0], .target_sum_local = 0.0 };
        }
        const target_g = u_clamped * sum_excl;
        var cum: f64 = 0.0;
        var chosen: usize = best_r;
        var prev_cum: f64 = 0.0;
        for (0..n) |r| {
            if (w_excl[r] <= 0.0) continue;
            if (cum + w_excl[r] >= target_g) {
                chosen = r;
                prev_cum = cum;
                break;
            }
            cum += w_excl[r];
            chosen = r;
            prev_cum = cum;
        }
        const u_local = @max(0.0, target_g - prev_cum);
        const mr_c: f64 = @floatCast(stats[chosen][0]);
        const scale_r = if (std.math.isFinite(mr_c) and std.math.isFinite(comb.max_g))
            @exp((mr_c - comb.max_g) * inv_t)
        else
            1.0;
        const target_local: f64 = if (scale_r > 0.0) u_local / scale_r else 0.0;
        return .{
            .rank_idx = chosen,
            .local_max = stats[chosen][0],
            .target_sum_local = @floatCast(@min(target_local, @as(f64, @floatCast(stats[chosen][1])))),
        };
    }

    fn dispatchSampleCdfOnRank(
        self: *Hy41Runtime,
        rank_idx: usize,
        row: u32,
        inv_temp: f32,
        local_max: f32,
        target_sum_local: f32,
        exclude_tok: u32,
    ) !u32 {
        const rc = &self.ranks[rank_idx];
        const lv_count = rc.weights.plan.local_vocab_count;
        const lv_start = rc.weights.plan.local_vocab_start;
        const row_va = rc.logits_f32.va + @as(u64, row) * lv_count * @sizeOf(f32);
        const packed_meta: u64 = @as(u64, @as(u32, @bitCast(local_max))) |
            (@as(u64, @as(u32, @bitCast(target_sum_local))) << 32);
        const cdf_a = hy_abi.Hix2Hy41DflyFuseArgs{
            .blocks_va = row_va,
            .gate0_va = packed_meta,
            .out_va = rc.sample_out_tok.va,
            .batch_size = lv_count,
            .block_size = lv_start,
            .hidden = exclude_tok,
            .bias_f32 = inv_temp,
        };
        try self.device.submitKernel(rc.q, rc.kernels.dfly.sample_cdf_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cdf_a), null);
        try self.device.submitBarrier(rc.q, &.{}, &rc.sig);
        try self.device.waitSignal(rc.q, &rc.sig, 60 * 1_000_000_000);
        var tok: u32 = 0;
        try self.device.copyD2H(std.mem.asBytes(&tok), rc.scratch_arena.buf, rc.sample_out_tok.offset);
        return tok;
    }

    /// Exact lossless GPU softmax sampling for a single target row (`top_k == 0`, `top_p >= 1.0`, `temperature > 0`).
    /// Transfers only 16 bytes/rank of stats + 4 bytes winner (eliminates 1.5 MiB logits D2H).
    pub fn sampleRowGpu(self: *Hy41Runtime, row: u32, temperature: f32, rand_u: f64, exclude_tok: u32) !u32 {
        const inv_temp: f32 = 1.0 / temperature;
        const n_ranks = self.ranks.len;
        for (self.ranks) |*rc| {
            const lv_count = rc.weights.plan.local_vocab_count;
            const lv_start = rc.weights.plan.local_vocab_start;
            const row_va = rc.logits_f32.va + @as(u64, row) * lv_count * @sizeOf(f32);
            const st_a = hy_abi.Hix2Hy41DflyFuseArgs{
                .blocks_va = row_va,
                .fused_va = 0,
                .out_va = rc.sample_stats.va,
                .batch_size = lv_count,
                .block_size = lv_start,
                .hidden = 1,
                .bias_f32 = inv_temp,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dfly.softmax_stats_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&st_a), null);
        }
        try self.syncAll();
        var stats_buf: [16][4]f32 = @splat(@splat(0));
        for (self.ranks, 0..) |*rc, ri| {
            try self.device.copyD2H(std.mem.asBytes(&stats_buf[ri]), rc.scratch_arena.buf, rc.sample_stats.offset);
        }
        const pick = pickResidualRankAndTarget(stats_buf[0..n_ranks], inv_temp, false, rand_u);
        return self.dispatchSampleCdfOnRank(pick.rank_idx, row, inv_temp, pick.local_max, pick.target_sum_local, exclude_tok);
    }

    /// Exact lossless GPU Leviathan/Chen rejection sampling for DFly2.1 speculative verify
    /// (`temperature > 0`, `top_k == 0`, `top_p >= 1.0`). Eliminates all 1.5 MiB logits D2H.
    fn sampleResidualTokenGpu(
        self: *Hy41Runtime,
        row: u32,
        inv_temp: f32,
        max_t: f32,
        inv_sum_t: f32,
        max_q: f32,
        inv_sum_q: f32,
        u_res: f64,
    ) !?u32 {
        const n_ranks = self.ranks.len;
        const g0 = packF32Pair(max_t, inv_sum_t);
        const g1 = packF32Pair(max_q, inv_sum_q);
        for (self.ranks) |*rc| {
            const lv_count = rc.weights.plan.local_vocab_count;
            const rs_a = hy_abi.Hix2Hy41DflyFuseArgs{
                .blocks_va = rc.logits_f32.va + @as(u64, row) * lv_count * @sizeOf(f32),
                .fused_va = rc.dfly_draft_logits_f32.va + @as(u64, row) * lv_count * @sizeOf(f32),
                .gate0_va = g0,
                .gate1_va = g1,
                .out_va = rc.sample_stats.va,
                .batch_size = lv_count,
                .bias_f32 = inv_temp,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dfly.residual_stats_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rs_a), null);
        }
        try self.syncAll();
        var masses: [16]f32 = @splat(0);
        var total: f64 = 0.0;
        var best_r: usize = 0;
        var best_m: f32 = -1.0;
        for (self.ranks, 0..) |*rc, ri| {
            try self.device.copyD2H(std.mem.asBytes(&masses[ri]), rc.scratch_arena.buf, rc.sample_stats.offset);
            const mv = if (std.math.isFinite(masses[ri]) and masses[ri] > 0.0) masses[ri] else 0.0;
            masses[ri] = mv;
            total += @as(f64, @floatCast(mv));
            if (mv > best_m) {
                best_m = mv;
                best_r = ri;
            }
        }
        if (total <= 0.0 or !std.math.isFinite(total)) return null;
        const u_c = @min(@max(u_res, 0.0), 1.0 - 1e-12);
        const target_g = u_c * total;
        var cum: f64 = 0.0;
        var chosen: usize = best_r;
        var prev_cum: f64 = 0.0;
        for (0..n_ranks) |ri| {
            const mw: f64 = @floatCast(masses[ri]);
            if (mw <= 0.0) continue;
            if (cum + mw >= target_g) {
                chosen = ri;
                prev_cum = cum;
                break;
            }
            cum += mw;
            chosen = ri;
            prev_cum = cum;
        }
        const local_target: f32 = @floatCast(@min(@max(0.0, target_g - prev_cum), @as(f64, @floatCast(masses[chosen]))));
        const wrc = &self.ranks[chosen];
        const lv_count = wrc.weights.plan.local_vocab_count;
        const lv_start = wrc.weights.plan.local_vocab_start;
        const rc_a = hy_abi.Hix2Hy41DflyFuseArgs{
            .blocks_va = wrc.logits_f32.va + @as(u64, row) * lv_count * @sizeOf(f32),
            .fused_va = wrc.dfly_draft_logits_f32.va + @as(u64, row) * lv_count * @sizeOf(f32),
            .gate0_va = g0,
            .gate1_va = g1,
            .gate2_va = @as(u64, @as(u32, @bitCast(local_target))),
            .out_va = wrc.sample_out_tok.va,
            .batch_size = lv_count,
            .block_size = lv_start,
            .bias_f32 = inv_temp,
        };
        try self.device.submitKernel(wrc.q, wrc.kernels.dfly.sample_residual_cdf_f32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rc_a), null);
        try self.device.submitBarrier(wrc.q, &.{}, &wrc.sig);
        try self.device.waitSignal(wrc.q, &wrc.sig, 60 * 1_000_000_000);
        var tok: u32 = 0;
        try self.device.copyD2H(std.mem.asBytes(&tok), wrc.scratch_arena.buf, wrc.sample_out_tok.offset);
        return tok;
    }

    pub fn verifySampledGpu(
        self: *Hy41Runtime,
        anchor_pos: u32,
        draft: []const u32,
        temperature: f32,
        seed: u64,
        base_generated: usize,
        draft_meta: ?*const DflyDraftSampleMeta,
    ) !hy_dfly.VerifyOutcome {
        const n_draft = draft.len;
        const n_rows: u32 = @intCast(n_draft + 1);
        std.debug.assert(n_rows <= hy_dfly.MAX_BLOCK_SIZE);
        const inv_temp: f32 = 1.0 / temperature;
        const n_ranks = self.ranks.len;

        var dt_host: [hy_dfly.MAX_BLOCK_SIZE]u32 = @splat(0xffffffff);
        @memcpy(dt_host[0..n_draft], draft);

        for (self.ranks) |*rc| {
            try self.device.copyH2D(rc.scratch_arena.buf, rc.sample_draft_toks.offset, std.mem.sliceAsBytes(dt_host[0..n_rows]));
            const lv_count = rc.weights.plan.local_vocab_count;
            const lv_start = rc.weights.plan.local_vocab_start;
            const st_a = hy_abi.Hix2Hy41DflyFuseArgs{
                .blocks_va = rc.logits_f32.va,
                .fused_va = rc.sample_draft_toks.va,
                .out_va = rc.sample_stats.va,
                .batch_size = lv_count,
                .block_size = lv_start,
                .hidden = n_rows,
                .bias_f32 = inv_temp,
            };
            try self.device.submitKernel(rc.q, rc.kernels.dfly.softmax_stats_f32, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&st_a), null);
        }
        try self.syncAll();

        var all_stats: [16][hy_dfly.MAX_BLOCK_SIZE][4]f32 = undefined;
        for (self.ranks, 0..) |*rc, ri| {
            try self.device.copyD2H(
                std.mem.sliceAsBytes(all_stats[ri][0..n_rows]),
                rc.scratch_arena.buf,
                rc.sample_stats.offset,
            );
        }

        var out_s = hy_dfly.VerifyOutcome{
            .accepted_count = 0,
            .emit_count = 0,
            .next_anchor = 0,
            .next_pos = anchor_pos,
        };
        var row_stats: [16][4]f32 = undefined;
        var accepted: u32 = 0;
        for (0..n_draft) |k| {
            for (0..n_ranks) |ri| row_stats[ri] = all_stats[ri][k];
            const comb = combineRankSoftmaxStats(row_stats[0..n_ranks], inv_temp);
            if (!std.math.isFinite(comb.max_g) or comb.sum_g <= 0.0) return error.NonFiniteLogits;
            const draw_base: u64 = (base_generated + k) * 2;
            const u_acc: f64 = util.sampling.randU01FromSeed(seed, draw_base);
            const u_res: f64 = util.sampling.randU01FromSeed(seed, draw_base + 1);
            const accept_prob: f64 = if (draft_meta) |dm|
                (if (dm.q_prob[k] > 0.0) @min(1.0, comb.p_draft / dm.q_prob[k]) else 1.0)
            else
                comb.p_draft;
            if (u_acc < accept_prob) {
                out_s.emit_tokens[k] = draft[k];
                accepted += 1;
                continue;
            }
            const rep_tok: u32 = blk_rep: {
                if (draft_meta) |dm| {
                    if (try self.sampleResidualTokenGpu(
                        @intCast(k),
                        inv_temp,
                        @floatCast(comb.max_g),
                        @floatCast(1.0 / comb.sum_g),
                        dm.max_q[k],
                        dm.inv_sum_q[k],
                        u_res,
                    )) |rtok| {
                        break :blk_rep rtok;
                    }
                }
                const pick = pickResidualRankAndTarget(row_stats[0..n_ranks], inv_temp, true, u_res);
                break :blk_rep try self.dispatchSampleCdfOnRank(pick.rank_idx, @intCast(k), inv_temp, pick.local_max, pick.target_sum_local, draft[k]);
            };
            out_s.emit_tokens[k] = rep_tok;
            out_s.accepted_count = accepted;
            out_s.emit_count = accepted + 1;
            out_s.next_anchor = rep_tok;
            out_s.next_pos = anchor_pos + out_s.emit_count;
            return out_s;
        }
        // All draft tokens accepted: sample bonus token from row `n_draft`.
        for (0..n_ranks) |ri| row_stats[ri] = all_stats[ri][n_draft];
        const comb_b = combineRankSoftmaxStats(row_stats[0..n_ranks], inv_temp);
        if (!std.math.isFinite(comb_b.max_g) or comb_b.sum_g <= 0.0) return error.NonFiniteLogits;
        const u_bonus: f64 = util.sampling.randU01FromSeed(seed, (base_generated + n_draft) * 2);
        const pick_b = pickResidualRankAndTarget(row_stats[0..n_ranks], inv_temp, false, u_bonus);
        const bonus_tok = try self.dispatchSampleCdfOnRank(pick_b.rank_idx, @intCast(n_draft), inv_temp, pick_b.local_max, pick_b.target_sum_local, 0xffffffff);
        out_s.emit_tokens[n_draft] = bonus_tok;
        out_s.accepted_count = accepted;
        out_s.emit_count = accepted + 1;
        out_s.next_anchor = bonus_tok;
        out_s.next_pos = anchor_pos + out_s.emit_count;
        return out_s;
    }
};

test "Hy41Runtime combineRankSoftmaxStats and pickResidualRankAndTarget match full-vocab softmax" {
    const logits = [_]f32{
        -1.2, 0.5, 2.1, -0.3, // rank 0
        0.8, 3.0, -2.5, 1.4,  // rank 1
        1.1, -0.7, 2.8, 0.2,  // rank 2
        -0.4, 1.9, 0.6, 2.2,  // rank 3
    };
    const temp: f32 = 0.6;
    const inv_t: f32 = 1.0 / temp;
    const draft_tok: usize = 2; // in rank 0

    // Reference full-vocab softmax in f64
    var max_ref: f64 = -std.math.inf(f64);
    for (logits) |v| max_ref = @max(max_ref, @as(f64, @floatCast(v)));
    var sum_ref: f64 = 0.0;
    var probs: [16]f64 = undefined;
    for (logits, 0..) |v, i| {
        const e = @exp((@as(f64, @floatCast(v)) - max_ref) * @as(f64, @floatCast(inv_t)));
        probs[i] = e;
        sum_ref += e;
    }
    for (&probs) |*p| p.* /= sum_ref;

    // Build 4-rank stats identically to hix2_hy41_softmax_stats_f32
    var stats: [4][4]f32 = undefined;
    for (0..4) |r| {
        var mr: f32 = -std.math.inf(f32);
        for (0..4) |j| mr = @max(mr, logits[r * 4 + j]);
        var sr: f32 = 0.0;
        for (0..4) |j| sr += @exp((logits[r * 4 + j] - mr) * inv_t);
        const dr: f32 = if (draft_tok >= r * 4 and draft_tok < (r + 1) * 4) logits[draft_tok] else -std.math.inf(f32);
        stats[r] = .{ mr, sr, dr, 0.0 };
    }

    const comb = Hy41Runtime.combineRankSoftmaxStats(&stats, inv_t);
    try std.testing.expectApproxEqAbs(probs[draft_tok], comb.p_draft, 1e-5);

    // Check residual CDF marginal distribution matches exact excluded softmax across 1000 stratified u values.
    var counts: [16]usize = @splat(0);
    const n_grid: usize = 1000;
    for (0..n_grid) |gi| {
        const u = (@as(f64, @floatFromInt(gi)) + 0.5) / @as(f64, @floatFromInt(n_grid));
        const pick = Hy41Runtime.pickResidualRankAndTarget(&stats, inv_t, true, u);
        // Simulate hix2_hy41_sample_cdf_f32 on chosen rank
        var cum: f32 = 0.0;
        var winner: usize = pick.rank_idx * 4 + 3;
        for (0..4) |j| {
            const g = pick.rank_idx * 4 + j;
            if (g == draft_tok) continue;
            cum += @exp((logits[g] - pick.local_max) * inv_t);
            if (cum >= pick.target_sum_local) {
                winner = g;
                break;
            }
        }
        try std.testing.expect(winner != draft_tok);
        counts[winner] += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), counts[draft_tok]);
    const denom = 1.0 - probs[draft_tok];
    for (0..16) |i| {
        if (i == draft_tok) continue;
        const expected = probs[i] / denom;
        const got = @as(f64, @floatFromInt(counts[i])) / @as(f64, @floatFromInt(n_grid));
        try std.testing.expectApproxEqAbs(expected, got, 0.005);
    }
}


test "coupled speculative accept min(1, p/q) + residual max(0, p-q) reproduces exact target p" {
    const p = [_]f64{ 0.45, 0.30, 0.15, 0.10 };
    const q = [_]f64{ 0.25, 0.40, 0.20, 0.15 };
    var res: [4]f64 = undefined;
    var res_sum: f64 = 0.0;
    for (0..4) |i| {
        res[i] = @max(0.0, p[i] - q[i]);
        res_sum += res[i];
    }
    var out_prob: [4]f64 = @splat(0.0);
    for (0..4) |d| {
        const acc = @min(1.0, p[d] / q[d]);
        out_prob[d] += q[d] * acc;
        const rej = q[d] * (1.0 - acc);
        for (0..4) |i| out_prob[i] += rej * (res[i] / res_sum);
    }
    for (0..4) |i| try std.testing.expectApproxEqAbs(p[i], out_prob[i], 1e-12);
    // Expected acceptance rate must equal sum min(p, q) = 1 - TV(p, q) = 0.80
    var e_acc: f64 = 0.0;
    for (0..4) |d| e_acc += q[d] * @min(1.0, p[d] / q[d]);
    try std.testing.expectApproxEqAbs(@as(f64, 0.80), e_acc, 1e-12);
}
