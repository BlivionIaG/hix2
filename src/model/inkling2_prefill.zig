const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const hi2 = @import("../loader/hi2_repack.zig");
const ArenaMod = @import("../mem/arena.zig");
const PagerMod = @import("../mem/kv_conv_pager.zig");
const cfg = @import("inkling2_config.zig").Inkling2Config;
const layer0 = @import("inkling2_layer0.zig");
const decode = @import("inkling2_decode.zig");
const p2p_tp = @import("../sched/p2p_tp.zig");

const SEED_BASE: u64 = decode.SEED_BASE;
const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const EXPERT_MOD: usize = decode.EXPERT_MOD;
const SOFTCAP: f32 = decode.SOFTCAP;
const NUM_TAPS: usize = decode.NUM_TAPS;

comptime {
    if (@sizeOf(abi.Hix2DenseGemmSeg) != 48) @compileError("Hix2DenseGemmSeg size mismatch");
    if (@sizeOf(abi.Hix2DenseGemmArgs) != 304) @compileError("Hix2DenseGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2RouterPrefillArgs) != 64) @compileError("Hix2RouterPrefillArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeCtaInfo) != 16) @compileError("Hix2MoeCtaInfo size mismatch");
    if (@sizeOf(abi.Hix2MoeSortTilesArgs) != 48) @compileError("Hix2MoeSortTilesArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeFwhtI8Args) != 80) @compileError("Hix2MoeFwhtI8Args size mismatch");
    if (@sizeOf(abi.Hix2MoePrefillA8Args) != 72) @compileError("Hix2MoePrefillA8Args size mismatch");
    if (@sizeOf(abi.Hix2PrefillKvPrepArgs) != 120) @compileError("Hix2PrefillKvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillKvStateCommitArgs) != 48) @compileError("Hix2PrefillKvStateCommitArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnArgs) != 144) @compileError("Hix2PrefillAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnSplitArgs) != 176) @compileError("Hix2PrefillAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnCombineArgs) != 72) @compileError("Hix2PrefillAttnCombineArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillEmbedArgs) != 48) @compileError("Hix2PrefillEmbedArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnResArgs) != 80) @compileError("Hix2PrefillAttnResArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillMsgPrepArgs) != 48) @compileError("Hix2PrefillMsgPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillMsgMixArgs) != 80) @compileError("Hix2PrefillMsgMixArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillSconvResArgs) != 80) @compileError("Hix2PrefillSconvResArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillMoeAccumArgs) != 64) @compileError("Hix2PrefillMoeAccumArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillFinalNormArgs) != 48) @compileError("Hix2PrefillFinalNormArgs size mismatch");
    if (@sizeOf(abi.Hix2SoftcapArgmaxArgs) != 24) @compileError("Hix2SoftcapArgmaxArgs size mismatch");
}

const SconvCommitArgs = extern struct {
    src_f16_va: u64,
    state_f32_va: u64,
    m_tokens: u32,
    hidden_size: u32,
};

const MoeCommitArgs = extern struct {
    expert_outs_va: u64,
    router_wts_va: u64,
    mlp_state_va: u64,
    m_tokens: u32,
    hidden_size: u32,
    top_k: u32,
    pad: u32 = 0,
};

const CaptureTapArgs = extern struct {
    src_f32_va: u64,
    dst_bf16_va: u64,
    hidden_size: u32,
    pad: u32 = 0,
};

const CopyF32Args = extern struct {
    src_va: u64,
    dst_va: u64,
    count: u32,
    pad: u32 = 0,
};

const MoeWeightedSumF16Args = extern struct {
    expert_outs_va: u64,
    router_wts_va: u64,
    out_f16_va: u64,
    m_tokens: u32,
    hidden_size: u32,
    top_k: u32,
    pad: u32 = 0,
};

const SoftcapArgmaxValArgs = extern struct {
    logits_va: u64,
    out_val_va: u64,
    out_idx_va: u64,
    vocab_size: u32,
    softcap: f32,
};

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_k: u32 = 0,
    top_p: f32 = 1.0,
    seed: u64 = 0,
};

pub fn randU01FromSeed(seed: u64, step: u64) f32 {
    var z: u64 = seed ^ (step *% 0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    z = z ^ (z >> 31);
    const mant: u32 = @truncate((z >> 40) & 0x00FF_FFFF);
    const u = (@as(f32, @floatFromInt(mant)) + 0.5) / 16777216.0;
    return @min(0.9999999, @max(1.0e-7, u));
}

pub const Phase3Kernels = struct {
    dense_gemm_128x128: hal.KernelDesc,
    dense_gemm_64x128: hal.KernelDesc,
    moe_router_topk8_prefill: hal.KernelDesc,
    moe_sort_tiles_prefill: hal.KernelDesc,
    moe_fwht_i8_prefill: hal.KernelDesc,
    moe_prefill_a8_v8: hal.KernelDesc,
    kv_prep_paged: hal.KernelDesc,
    kv_state_commit: hal.KernelDesc,
    attn_tiled_fp16: hal.KernelDesc,
    attn_tiled_i8: hal.KernelDesc,
    attn_l3_split_fp16: hal.KernelDesc,
    attn_l3_split_i8: hal.KernelDesc,
    attn_l3_combine: hal.KernelDesc,
    embed_norm: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_prep: hal.KernelDesc,
    msg_gate_mix_norm: hal.KernelDesc,
    sconv_residual: hal.KernelDesc,
    sconv_state_commit_f16: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    moe_state_commit: hal.KernelDesc,
    capture_tap_bf16: hal.KernelDesc,
    copy_f32: hal.KernelDesc,
    final_norm_tap: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    dense_gemv: hal.KernelDesc,
    decode_megakernel: hal.KernelDesc,
    vis_inject: ?hal.KernelDesc = null,
    copy_bytes_u32: ?hal.KernelDesc = null,
    sample_logits: ?hal.KernelDesc = null,
    moe_weighted_sum_f32: ?hal.KernelDesc = null,
    sconv_residual_f32: ?hal.KernelDesc = null,
    sconv_state_commit_f32: ?hal.KernelDesc = null,
    softcap_argmax_val: ?hal.KernelDesc = null,
    moe_group: ?hal.KernelDesc = null,
    moe_fwht_scale: ?hal.KernelDesc = null,
    hi2_moe: ?hal.KernelDesc = null,
};

pub fn loadPhase3KernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    load_vit_inject: bool,
) !Phase3Kernels {
    var path_buf: [512]u8 = undefined;

    const dgemm_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/dense_gemm_rdna2.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(dgemm_elf);
    const dgemm_mod = try device.loadHsaco(dev_idx, dgemm_elf);

    const pa8_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/hi2_prefill_a8_rdna2.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(pa8_elf);
    const pa8_mod = try device.loadHsaco(dev_idx, pa8_elf);

    const pattn_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/inkling2_prefill_attn.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(pattn_elf);
    const pattn_mod = try device.loadHsaco(dev_idx, pattn_elf);

    const pglue_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/inkling2_prefill_glue.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(pglue_elf);
    const pglue_mod = try device.loadHsaco(dev_idx, pglue_elf);

    const attn_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/inkling2_attn.hsaco", .{hsaco_dir}), allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(attn_elf);
    const attn_mod = try device.loadHsaco(dev_idx, attn_elf);

    const mega_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/decode_megakernel.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(mega_elf);
    const mega_mod = try device.loadHsaco(dev_idx, mega_elf);

    const bdec_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/inkling2_batched_decode.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(bdec_elf);
    const bdec_mod = try device.loadHsaco(dev_idx, bdec_elf);

    var vis_inject_k: ?hal.KernelDesc = null;
    if (load_vit_inject) {
        const vit_elf = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&path_buf, "{s}/inkling2_vit.hsaco", .{hsaco_dir}), allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(vit_elf);
        const vit_mod = try device.loadHsaco(dev_idx, vit_elf);
        vis_inject_k = try device.getKernel(vit_mod, "hix2_vit_inject_embeds");
    }

    return .{
        .dense_gemm_128x128 = try device.getKernel(dgemm_mod, "hix2_dense_gemm_128x128"),
        .dense_gemm_64x128 = try device.getKernel(dgemm_mod, "hix2_dense_gemm_64x128"),
        .moe_router_topk8_prefill = try device.getKernel(pa8_mod, "hix2_moe_router_topk8_prefill"),
        .moe_sort_tiles_prefill = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
        .moe_fwht_i8_prefill = try device.getKernel(pa8_mod, "hix2_moe_fwht_i8_prefill"),
        .moe_prefill_a8_v8 = try device.getKernel(pa8_mod, "hix2_moe_prefill_a8_v8"),
        .kv_prep_paged = try device.getKernel(pattn_mod, "hix2_prefill_kv_prep_paged"),
        .kv_state_commit = try device.getKernel(pattn_mod, "hix2_prefill_kv_state_commit"),
        .attn_tiled_fp16 = try device.getKernel(pattn_mod, "hix2_prefill_attn_tiled_fp16"),
        .attn_tiled_i8 = try device.getKernel(pattn_mod, "hix2_prefill_attn_tiled_i8"),
        .attn_l3_split_fp16 = try device.getKernel(pattn_mod, "hix2_prefill_attn_l3_split_fp16"),
        .attn_l3_split_i8 = try device.getKernel(pattn_mod, "hix2_prefill_attn_l3_split_i8"),
        .attn_l3_combine = try device.getKernel(pattn_mod, "hix2_prefill_attn_l3_combine"),
        .embed_norm = try device.getKernel(pglue_mod, "hix2_embed_norm_prefill"),
        .attn_res = try device.getKernel(pglue_mod, "hix2_attn_res_prefill"),
        .msg_gate_prep = try device.getKernel(pglue_mod, "hix2_msg_gate_prep_prefill"),
        .msg_gate_mix_norm = try device.getKernel(pglue_mod, "hix2_msg_gate_mix_norm_prefill"),
        .sconv_residual = try device.getKernel(pglue_mod, "hix2_sconv_residual_prefill"),
        .sconv_state_commit_f16 = try device.getKernel(pglue_mod, "hix2_sconv_state_commit_f16"),
        .moe_accum = try device.getKernel(pglue_mod, "hix2_moe_accum_prefill"),
        .moe_state_commit = try device.getKernel(pglue_mod, "hix2_moe_state_commit"),
        .capture_tap_bf16 = try device.getKernel(pglue_mod, "hix2_capture_tap_bf16"),
        .copy_f32 = try device.getKernel(pglue_mod, "hix2_copy_f32"),
        .final_norm_tap = try device.getKernel(pglue_mod, "hix2_final_norm_tap_prefill"),
        .softcap_argmax = try device.getKernel(pglue_mod, "hix2_softcap_argmax_f32"),
        .dense_gemv = try device.getKernel(attn_mod, "hix2_dense_gemv_f16"),
        .decode_megakernel = try device.getKernel(mega_mod, "hix2_decode_megakernel"),
        .vis_inject = vis_inject_k,
        .copy_bytes_u32 = try device.getKernel(pglue_mod, "hix2_copy_bytes_u32"),
        .sample_logits = try device.getKernel(pglue_mod, "hix2_sample_logits_f32"),
        .moe_weighted_sum_f32 = try device.getKernel(pglue_mod, "hix2_moe_weighted_sum_f32"),
        .sconv_residual_f32 = try device.getKernel(pglue_mod, "hix2_sconv_residual_f32_prefill"),
        .sconv_state_commit_f32 = try device.getKernel(pglue_mod, "hix2_sconv_state_commit_f32"),
        .softcap_argmax_val = try device.getKernel(pglue_mod, "hix2_softcap_argmax_val_f32"),
        .moe_group = try device.getKernel(bdec_mod, "hix2_batched_moe_group"),
        .moe_fwht_scale = try device.getKernel(bdec_mod, "hix2_batched_moe_fwht_scale"),
        .hi2_moe = try device.getKernel(bdec_mod, "hix2_batched_hi2_moe"),
    };
}

pub const PrefillWorkspace = struct {
    arena: ArenaMod.VramArena,
    max_chunk: usize,
    tokens_s: ArenaMod.VramSlice,
    vis_pos_s: ArenaMod.VramSlice,
    hidden_s: ArenaMod.VramSlice,
    pre_hidden_s: ArenaMod.VramSlice,
    prev_hidden_s: ArenaMod.VramSlice,
    residual_s: ArenaMod.VramSlice,
    block_states_s: ArenaMod.VramSlice,
    prev_blocks_s: ArenaMod.VramSlice,
    messages_s: ArenaMod.VramSlice,
    ar_qkv_s: ArenaMod.VramSlice,
    cat_s: ArenaMod.VramSlice,
    msg_glow_s: ArenaMod.VramSlice,
    hq_s: ArenaMod.VramSlice,
    q_raw_s: ArenaMod.VramSlice,
    k_raw_s: ArenaMod.VramSlice,
    v_raw_s: ArenaMod.VramSlice,
    gate_raw_s: ArenaMod.VramSlice,
    rel_raw_s: ArenaMod.VramSlice,
    sinks_s: ArenaMod.VramSlice,
    dyn_k_s: ArenaMod.VramSlice,
    dyn_v_s: ArenaMod.VramSlice,
    attn_out_s: ArenaMod.VramSlice,
    split_o_s: ArenaMod.VramSlice,
    split_m_s: ArenaMod.VramSlice,
    split_l_s: ArenaMod.VramSlice,
    o_out_s: ArenaMod.VramSlice,
    post_attn_s: ArenaMod.VramSlice,
    ln2_s: ArenaMod.VramSlice,
    router_ids_s: ArenaMod.VramSlice,
    router_wts_s: ArenaMod.VramSlice,
    sorted_ids_s: ArenaMod.VramSlice,
    cta_info_s: ArenaMod.VramSlice,
    num_ctas_s: ArenaMod.VramSlice,
    x_i8_s: ArenaMod.VramSlice,
    x_sc_s: ArenaMod.VramSlice,
    gu_s: ArenaMod.VramSlice,
    expert_outs_s: ArenaMod.VramSlice,
    out_tok_s: ArenaMod.VramSlice,
    argmax_val_s: ArenaMod.VramSlice,
    argmax_idx_s: ArenaMod.VramSlice,
    verify_out_toks_s: ArenaMod.VramSlice,
    verify_logits_s: ArenaMod.VramSlice,
    verify_taps_s: ArenaMod.VramSlice,
    active_experts_s: ArenaMod.VramSlice,
    expert_offsets_s: ArenaMod.VramSlice,
    expert_pairs_s: ArenaMod.VramSlice,
    num_active_s: ArenaMod.VramSlice,
    moe_x_f16_s: ArenaMod.VramSlice,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
    max_tiles_dec_w13: u32,
    max_tiles_dec_w2: u32,

    pub fn init(device: hal.DeviceHAL, kind: hal.MemKind, max_chunk: usize, m: *const decode.MegaModel) !PrefillWorkspace {
        const H = cfg.hidden_size;
        const nh = m.num_heads;
        const nkv = m.num_kv_heads;
        const D = cfg.head_dim;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const inter = m.inter_local;
        const nh_sink_pad = (nh + 3) & ~@as(usize, 3);
        const top_k = cfg.num_experts_per_tok;
        const pairs = max_chunk * top_k;
        const emod: usize = m.expert_mod;
        const max_ctas = (pairs + 31) / 32 + emod;
        const v_size: usize = m.vocab_local;

        const max_rot_cols: usize = @max(@as(usize, H), @as(usize, m.tp_k_pad));
        const exact_bytes: usize =
            1_048_576 * @sizeOf(u32) +
            max_chunk * @sizeOf(u32) +
            max_chunk * H * @sizeOf(f32) * 4 +
            10 * max_chunk * H * @sizeOf(f32) * 2 +
            4 * max_chunk * H * @sizeOf(f32) +
            3 * max_chunk * H * @sizeOf(f32) +
            3 * max_chunk * 2 * H * @sizeOf(u16) +
            3 * max_chunk * cfg.loop_gate_rank * @sizeOf(f32) +
            3 * max_chunk * H * @sizeOf(u16) +
            max_chunk * (2 * q_ch + 2 * kv_ch + nh * cfg.d_rel + 2 * H) * @sizeOf(u16) +
            max_chunk * (nh_sink_pad + 2 * nkv * 4 + H) * @sizeOf(f32) +
            abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * (2 + D) * @sizeOf(f32) +
            pairs * (@sizeOf(u32) + @sizeOf(f32) + @sizeOf(i32) + H + @sizeOf(f32) + 2 * inter * 2 + H * 2) +
            max_ctas * @sizeOf(abi.Hix2MoeCtaInfo) +
            (2 * emod + 2 + pairs) * @sizeOf(u32) +
            pairs * max_rot_cols * @sizeOf(u16) +
            8 * v_size * @sizeOf(f32) +
            8 * (@sizeOf(f32) + @sizeOf(u32)) +
            8 * NUM_TAPS * H * @sizeOf(u16) +
            32 * 1024 * 1024;
        var arena = try ArenaMod.VramArena.init(device, m.dev_idx, exact_bytes, kind);
        errdefer arena.deinit(device);

        var mt_w13: u32 = m.max_tiles_a8_w1;
        var mt_w2: u32 = m.max_tiles_a8_w2;
        var mt_dec_w13: u32 = m.max_tiles_dec_w1;
        var mt_dec_w2: u32 = m.max_tiles_dec_w2;
        if (m.has_host_weights) {
            for (0..emod) |e| {
                const dw13 = m.packed_experts[e].desc_w13;
                const tw13 = (dw13.c3 + 511) / 512 + (dw13.c4 + 511) / 512 + (dw13.c2 + 511) / 512;
                if (tw13 > mt_w13) mt_w13 = tw13;
                const tdw13 = (dw13.c3 + 63) / 64 + (dw13.c4 + 63) / 64 + (dw13.c2 + 63) / 64;
                if (tdw13 > mt_dec_w13) mt_dec_w13 = tdw13;
                const dw2 = m.packed_experts[e].desc_w2;
                const tw2 = (dw2.c3 + 511) / 512 + (dw2.c4 + 511) / 512 + (dw2.c2 + 511) / 512;
                if (tw2 > mt_w2) mt_w2 = tw2;
                const tdw2 = (dw2.c3 + 63) / 64 + (dw2.c4 + 63) / 64 + (dw2.c2 + 63) / 64;
                if (tdw2 > mt_dec_w2) mt_dec_w2 = tdw2;
            }
        }

        return .{
            .arena = arena,
            .max_chunk = max_chunk,
            .tokens_s = try arena.alloc(1_048_576 * @sizeOf(u32), 64),
            .vis_pos_s = try arena.alloc(max_chunk * @sizeOf(u32), 64),
            .hidden_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .pre_hidden_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .prev_hidden_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .residual_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .block_states_s = try arena.alloc(10 * max_chunk * H * @sizeOf(f32), 64),
            .prev_blocks_s = try arena.alloc(10 * max_chunk * H * @sizeOf(f32), 64),
            .messages_s = try arena.alloc(4 * max_chunk * H * @sizeOf(f32), 64),
            .ar_qkv_s = try arena.alloc(3 * max_chunk * H * @sizeOf(f32), 64),
            .cat_s = try arena.alloc(3 * max_chunk * 2 * H * @sizeOf(u16), 64),
            .msg_glow_s = try arena.alloc(3 * max_chunk * cfg.loop_gate_rank * @sizeOf(f32), 64),
            .hq_s = try arena.alloc(3 * max_chunk * H * @sizeOf(u16), 64),
            .q_raw_s = try arena.alloc(max_chunk * q_ch * @sizeOf(u16), 64),
            .k_raw_s = try arena.alloc(max_chunk * kv_ch * @sizeOf(u16), 64),
            .v_raw_s = try arena.alloc(max_chunk * kv_ch * @sizeOf(u16), 64),
            .gate_raw_s = try arena.alloc(max_chunk * q_ch * @sizeOf(u16), 64),
            .rel_raw_s = try arena.alloc(max_chunk * nh * cfg.d_rel * @sizeOf(u16), 64),
            .sinks_s = try arena.alloc(max_chunk * nh_sink_pad * @sizeOf(f32), 64),
            .dyn_k_s = try arena.alloc(max_chunk * nkv * 4 * @sizeOf(f32), 64),
            .dyn_v_s = try arena.alloc(max_chunk * nkv * 4 * @sizeOf(f32), 64),
            .attn_out_s = try arena.alloc(max_chunk * q_ch * @sizeOf(u16), 64),
            .split_o_s = try arena.alloc(abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * D * @sizeOf(f32), 64),
            .split_m_s = try arena.alloc(abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * @sizeOf(f32), 64),
            .split_l_s = try arena.alloc(abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * @sizeOf(f32), 64),
            .o_out_s = try arena.alloc(max_chunk * H * @sizeOf(u16), 64),
            .post_attn_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .ln2_s = try arena.alloc(max_chunk * H * @sizeOf(u16), 64),
            .router_ids_s = try arena.alloc(pairs * @sizeOf(u32), 64),
            .router_wts_s = try arena.alloc(pairs * @sizeOf(f32), 64),
            .sorted_ids_s = try arena.alloc(pairs * @sizeOf(i32), 64),
            .cta_info_s = try arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 64),
            .num_ctas_s = try arena.alloc(@sizeOf(u32), 64),
            .x_i8_s = try arena.alloc(pairs * H, 64),
            .x_sc_s = try arena.alloc(pairs * @sizeOf(f32), 64),
            .gu_s = try arena.alloc(pairs * 2 * inter * @sizeOf(u16), 64),
            .expert_outs_s = try arena.alloc(pairs * H * @sizeOf(u16), 64),
            .out_tok_s = try arena.alloc(@sizeOf(u32), 64),
            .argmax_val_s = try arena.alloc(8 * @sizeOf(f32), 64),
            .argmax_idx_s = try arena.alloc(8 * @sizeOf(u32), 64),
            .verify_out_toks_s = try arena.alloc(8 * @sizeOf(u32), 64),
            .verify_logits_s = try arena.alloc(8 * v_size * @sizeOf(f32), 64),
            .verify_taps_s = try arena.alloc(8 * NUM_TAPS * H * @sizeOf(u16), 64),
            .active_experts_s = try arena.alloc(emod * @sizeOf(u32), 64),
            .expert_offsets_s = try arena.alloc((emod + 1) * @sizeOf(u32), 64),
            .expert_pairs_s = try arena.alloc(pairs * @sizeOf(u32), 64),
            .num_active_s = try arena.alloc(@sizeOf(u32), 64),
            .moe_x_f16_s = try arena.alloc(pairs * max_rot_cols * @sizeOf(u16), 64),
            .max_tiles_w13 = mt_w13,
            .max_tiles_w2 = mt_w2,
            .max_tiles_dec_w13 = mt_dec_w13,
            .max_tiles_dec_w2 = mt_dec_w2,
        };
    }

    pub fn deinit(self: *PrefillWorkspace, device: hal.DeviceHAL) void {
        self.arena.deinit(device);
    }
};

fn computePrefillL3Splits(pos_start: u32, cur_m: u32, window: u32, nkv: u32, cu_count: u32) struct { num_splits: u32, tiles_per_split: u32 } {
    if (window > 0) return .{ .num_splits = 1, .tiles_per_split = 0 };
    const t1: u32 = (pos_start + cur_m + 63) / 64;
    if (t1 <= 32) return .{ .num_splits = 1, .tiles_per_split = 0 };
    const l3_min: u32 = if (t1 <= 256) 4 else 8;
    const q_tiles: u32 = (cur_m + 15) / 16;
    const base_ctas: u32 = @max(@as(u32, 1), q_tiles * @max(@as(u32, 1), nkv));
    const cu_target: u32 = if (cu_count > 0) cu_count else 72;
    const cu_splits: u32 = (cu_target + base_ctas - 1) / base_ctas;
    const max_useful: u32 = @max(@as(u32, 1), t1 / 8);
    const num_splits: u32 = @min(abi.HIX2_PREFILL_MAX_SPLITS, @min(max_useful, @max(l3_min, cu_splits)));
    const tps: u32 = (t1 + num_splits - 1) / num_splits;
    return .{ .num_splits = num_splits, .tiles_per_split = tps };
}

fn submitDenseGemm(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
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

    const kernel = if (use_64) k.dense_gemm_64x128 else k.dense_gemm_128x128;
    try device.submitKernel(q, kernel, .{ g_cur, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null);
}

// ---------------------------------------------------------------------------
// Standalone FP64 Oracle Unit Tests (Step 7)
// ---------------------------------------------------------------------------

fn testDenseGemm(allocator: std.mem.Allocator, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, k: Phase3Kernels, kind: hal.MemKind, out: anytype) !void {
    var arena = try ArenaMod.VramArena.init(device, 0, 16 * 1024 * 1024, kind);
    defer arena.deinit(device);

    const M: usize = 128;
    const K: usize = 256;
    const N0: usize = 192;
    const N1: usize = 64;

    const x = try allocator.alloc(u16, M * K);
    defer allocator.free(x);
    const w0 = try allocator.alloc(u16, N0 * K);
    defer allocator.free(w0);
    const w1 = try allocator.alloc(u16, N1 * K);
    defer allocator.free(w1);
    for (x, 0..) |*v, i| v.* = layer0.detF16Bits(0x31001, i, 1.0 / 64.0);
    for (w0, 0..) |*v, i| v.* = layer0.detF16Bits(0x31002, i, 1.0 / 64.0);
    for (w1, 0..) |*v, i| v.* = layer0.detF16Bits(0x31003, i, 1.0 / 64.0);

    const x_s = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 64);
    const w0_s = try arena.allocUpload(device, std.mem.sliceAsBytes(w0), 64);
    const w1_s = try arena.allocUpload(device, std.mem.sliceAsBytes(w1), 64);
    const c0_s = try arena.alloc(M * N0 * @sizeOf(u16), 64);
    const c1_s = try arena.alloc(M * N1 * @sizeOf(f32), 64);

    const segs = [_]abi.Hix2DenseGemmSeg{
        .{ .x_va = x_s.va, .w_va = w0_s.va, .out_va = c0_s.va, .g_begin = 0, .g_end = 0, .n_rows = N0, .ldx = K, .ldo = N0, .out_f32 = 0 },
        .{ .x_va = x_s.va, .w_va = w1_s.va, .out_va = c1_s.va, .g_begin = 0, .g_end = 0, .n_rows = N1, .ldx = K, .ldo = N1, .out_f32 = 1 },
    };
    try submitDenseGemm(device, q, k, M, K, &segs, false);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got0 = try allocator.alloc(u16, M * N0);
    defer allocator.free(got0);
    const got1 = try allocator.alloc(f32, M * N1);
    defer allocator.free(got1);
    try arena.copyOut(device, std.mem.sliceAsBytes(got0), c0_s);
    try arena.copyOut(device, std.mem.sliceAsBytes(got1), c1_s);

    const ref0 = try allocator.alloc(f32, M * N0);
    defer allocator.free(ref0);
    const got0_f = try allocator.alloc(f32, M * N0);
    defer allocator.free(got0_f);
    for (0..M) |m_i| {
        for (0..N0) |n_i| {
            var acc: f64 = 0.0;
            for (0..K) |ki| {
                acc += layer0.f16BitsToF64(x[m_i * K + ki]) * layer0.f16BitsToF64(w0[n_i * K + ki]);
            }
            ref0[m_i * N0 + n_i] = @floatCast(layer0.roundF16(acc));
            got0_f[m_i * N0 + n_i] = @floatCast(layer0.f16BitsToF64(got0[m_i * N0 + n_i]));
        }
    }
    const st0 = layer0.compareF32(got0_f, ref0);
    if (st0.rel_l2 > 2.0e-3 or st0.max_abs > 5.0e-2) {
        try out.print("FAIL dense_gemm_128x128 seg0: rel_l2={e:.3} max_abs={e:.3} got0=({e:.3},{e:.3},{e:.3},{e:.3}) ref0=({e:.3},{e:.3},{e:.3},{e:.3})\n", .{
            st0.rel_l2, st0.max_abs, got0_f[0], got0_f[1], got0_f[2], got0_f[3], ref0[0], ref0[1], ref0[2], ref0[3],
        });
        try out.flush();
        return error.VerificationFailed;
    }

    const ref1 = try allocator.alloc(f32, M * N1);
    defer allocator.free(ref1);
    for (0..M) |m_i| {
        for (0..N1) |n_i| {
            var acc: f64 = 0.0;
            for (0..K) |ki| {
                acc += layer0.f16BitsToF64(x[m_i * K + ki]) * layer0.f16BitsToF64(w1[n_i * K + ki]);
            }
            ref1[m_i * N1 + n_i] = @floatCast(acc);
        }
    }
    const st1 = layer0.compareF32(got1, ref1);
    if (st1.rel_l2 > 5.0e-4 or st1.max_abs > 1.0e-2) {
        try out.print("FAIL dense_gemm_128x128 seg1: rel_l2={e:.3} max_abs={e:.3} got1=({e:.3},{e:.3}) ref1=({e:.3},{e:.3})\n", .{
            st1.rel_l2, st1.max_abs, got1[0], got1[1], ref1[0], ref1[1],
        });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] dense_gemm_128x128 (M={d}, K={d}, f16+f32 multi-seg): rel_l2=({e:.3}, {e:.3})\n", .{ M, K, st0.rel_l2, st1.rel_l2 });

    // Also verify 64x128 path (M=64)
    try submitDenseGemm(device, q, k, 64, K, &segs, true);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got1[0 .. 64 * N1]), .{ .va = c1_s.va, .offset = c1_s.offset, .size = 64 * N1 * @sizeOf(f32) });
    const st64 = layer0.compareF32(got1[0 .. 64 * N1], ref1[0 .. 64 * N1]);
    if (st64.rel_l2 > 5.0e-4 or st64.max_abs > 1.0e-2) {
        try out.print("FAIL dense_gemm_64x128: rel_l2={e:.3} max_abs={e:.3}\n", .{ st64.rel_l2, st64.max_abs });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] dense_gemm_64x128 (M=64, K={d}): rel_l2={e:.3}\n", .{ K, st64.rel_l2 });
    try out.flush();
}

fn testHi2PrefillA8(allocator: std.mem.Allocator, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, k: Phase3Kernels, kind: hal.MemKind, out: anytype) !void {
    var arena = try ArenaMod.VramArena.init(device, 0, 32 * 1024 * 1024, kind);
    defer arena.deinit(device);

    const M: usize = 64;
    const K: usize = 512;
    const R: usize = 512;
    const top_k: usize = 1;
    var exp_raw: layer0.ExpertRaw = undefined;
    exp_raw.allocator = allocator;
    exp_raw.cb2 = hi2.GAUSS_LM_2;
    exp_raw.cb3 = hi2.GAUSS_LM_3;
    exp_raw.cb4 = hi2.GAUSS_LM_4;
    try layer0.buildSynthHi2Matrix(allocator, R, K, 0x9911, &exp_raw.w13_codes, &exp_raw.w13_off, &exp_raw.w13_rscale, &exp_raw.w13_nbits, &exp_raw.w13_cscale);
    defer allocator.free(exp_raw.w13_codes);
    defer allocator.free(exp_raw.w13_off);
    defer allocator.free(exp_raw.w13_rscale);
    defer allocator.free(exp_raw.w13_nbits);
    defer allocator.free(exp_raw.w13_cscale);

    const slice_in = hi2.RawHi2Tensor{
        .r_total = R,
        .k_pad = K,
        .codes = exp_raw.w13_codes,
        .code_off = exp_raw.w13_off,
        .row_scale = exp_raw.w13_rscale,
        .row_nbits = exp_raw.w13_nbits,
        .col_scale = exp_raw.w13_cscale,
        .cb2 = hi2.GAUSS_LM_2,
        .cb3 = hi2.GAUSS_LM_3,
        .cb4 = hi2.GAUSS_LM_4,
    };
    var rep = try hi2.repackHi2Slice(allocator, slice_in);
    defer rep.deinit();

    const desc = abi.Hix2Hi2ExpertDesc{
        .w_i3_va = if (rep.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i3), 64)).va else 0,
        .w_i4_va = if (rep.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i4), 64)).va else 0,
        .w_i2_va = if (rep.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i2), 64)).va else 0,
        .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_scale_sorted), 64)).va,
        .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_id), 64)).va,
        .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.inv_col_scale.?), 64)).va,
        .cb2_va = 0,
        .cb4_va = 0,
        .w_i3_i8_va = 0,
        .w_i4_i8_va = 0,
        .w_i2_i8_va = 0,
        .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_scale_i8), 64)).va,
        .cb3_pack = rep.cb3_pack,
        .cb2_i8 = rep.cb2_i8,
        .cb3_i8 = rep.cb3_i8,
        .cb4_i8 = rep.cb4_i8,
        .r_total = rep.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = rep.k_pad,
    };
    const desc_s = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);

    const x = try allocator.alloc(u16, M * K);
    defer allocator.free(x);
    for (x, 0..) |*v, i| v.* = layer0.detF16Bits(0x32001, i, 1.0 / 32.0);
    const x_s = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 64);

    const rids = try allocator.alloc(u32, M * top_k);
    defer allocator.free(rids);
    @memset(rids, 0);
    const rids_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rids), 64);

    const sorted_s = try arena.alloc(M * @sizeOf(i32), 64);
    const cta_s = try arena.alloc(((M + 31) / 32 + 1) * @sizeOf(abi.Hix2MoeCtaInfo), 64);
    const ncta_s = try arena.alloc(@sizeOf(u32), 64);
    const xi8_s = try arena.alloc(M * K, 64);
    const xsc_s = try arena.alloc(M * @sizeOf(f32), 64);
    const out_s = try arena.alloc(M * R * @sizeOf(u16), 64);

    const sort_args = abi.Hix2MoeSortTilesArgs{
        .router_ids_va = rids_s.va,
        .sorted_ids_va = sorted_s.va,
        .cta_info_va = cta_s.va,
        .num_ctas_va = ncta_s.va,
        .m_tokens = M,
        .top_k = top_k,
        .expert_mod = 1,
        .tile_bm = 32,
    };
    try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_args), null);

    const fw_args = abi.Hix2MoeFwhtI8Args{
        .x_va = x_s.va,
        .experts_desc_va = desc_s.va,
        .router_ids_va = rids_s.va,
        .out_i8_va = xi8_s.va,
        .out_sc_va = xsc_s.va,
        .pairs = M,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_len = K,
        .k_pad = K,
        .use_swiglu = 0,
        .gate_cap = 0.0,
        .up_cap = 0.0,
    };
    try device.submitKernel(q, k.moe_fwht_i8_prefill, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null);

    const nt = (desc.c3 + 511) / 512 + (desc.c4 + 511) / 512 + (desc.c2 + 511) / 512;
    const mm_args = abi.Hix2MoePrefillA8Args{
        .x_i8_va = xi8_s.va,
        .x_sc_va = xsc_s.va,
        .sorted_ids_va = sorted_s.va,
        .cta_info_va = cta_s.va,
        .num_ctas_va = ncta_s.va,
        .experts_desc_va = desc_s.va,
        .out_f16_va = out_s.va,
        .pairs = M,
        .x_src_div = 1,
        .out_stride = R,
        .expert_mod = 1,
    };
    try device.submitKernel(q, k.moe_prefill_a8_v8, .{ (M + 31) / 32 + 1, nt, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got = try allocator.alloc(u16, M * R);
    defer allocator.free(got);
    try arena.copyOut(device, std.mem.sliceAsBytes(got), out_s);

    const ref_u16 = try allocator.alloc(u16, M * R);
    defer allocator.free(ref_u16);
    try hi2.evalHi2GemvCpuF64(allocator, slice_in, x, M, K, 0, 0, abi.HIX2_SEED_COL, ref_u16);

    const got_f = try allocator.alloc(f32, M * R);
    defer allocator.free(got_f);
    const ref_f = try allocator.alloc(f32, M * R);
    defer allocator.free(ref_f);
    for (0..M * R) |i| {
        got_f[i] = @floatCast(layer0.f16BitsToF64(got[i]));
        ref_f[i] = @floatCast(layer0.f16BitsToF64(ref_u16[i]));
    }
    const st = layer0.compareF32(got_f, ref_f);
    if (st.rel_l2 > 3.5e-2) {
        try out.print("FAIL hi2_prefill_a8_v8: rel_l2={e:.3} max_abs={e:.3}\n", .{ st.rel_l2, st.max_abs });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] hi2_prefill_a8_v8 (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ M, R, K, st.rel_l2, st.max_abs });

    // Also test W2 path with use_swiglu=1, K=1152 (tiles=9 > 8), R=2304
    {
        const mark2 = arena.mark();
        defer arena.reset(mark2);
        const Mw: usize = 16;
        const Kw: usize = 1152;
        const Rw: usize = 2304;
        var e2: layer0.ExpertRaw = undefined;
        e2.allocator = allocator;
        e2.cb2 = hi2.GAUSS_LM_2;
        e2.cb3 = hi2.GAUSS_LM_3;
        e2.cb4 = hi2.GAUSS_LM_4;
        try layer0.buildSynthHi2Matrix(allocator, Rw, Kw, 0x9922, &e2.w2_codes, &e2.w2_off, &e2.w2_rscale, &e2.w2_nbits, &e2.w2_cscale);
        defer allocator.free(e2.w2_codes);
        defer allocator.free(e2.w2_off);
        defer allocator.free(e2.w2_rscale);
        defer allocator.free(e2.w2_nbits);
        defer allocator.free(e2.w2_cscale);

        const s2_in = hi2.RawHi2Tensor{
            .r_total = Rw,
            .k_pad = Kw,
            .codes = e2.w2_codes,
            .code_off = e2.w2_off,
            .row_scale = e2.w2_rscale,
            .row_nbits = e2.w2_nbits,
            .col_scale = e2.w2_cscale,
            .cb2 = hi2.GAUSS_LM_2,
            .cb3 = hi2.GAUSS_LM_3,
            .cb4 = hi2.GAUSS_LM_4,
        };
        var r2 = try hi2.repackHi2Slice(allocator, s2_in);
        defer r2.deinit();

        const d2 = abi.Hix2Hi2ExpertDesc{
            .w_i3_va = if (r2.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i3), 64)).va else 0,
            .w_i4_va = if (r2.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i4), 64)).va else 0,
            .w_i2_va = if (r2.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i2), 64)).va else 0,
            .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_scale_sorted), 64)).va,
            .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_id), 64)).va,
            .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.inv_col_scale.?), 64)).va,
            .cb2_va = 0,
            .cb4_va = 0,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_scale_i8), 64)).va,
            .cb3_pack = r2.cb3_pack,
            .cb2_i8 = r2.cb2_i8,
            .cb3_i8 = r2.cb3_i8,
            .cb4_i8 = r2.cb4_i8,
            .r_total = r2.r_total,
            .c3 = r2.c3,
            .c4 = r2.c4,
            .c2 = r2.c2,
            .k_pad = r2.k_pad,
        };
        const d2_s = try arena.allocUpload(device, std.mem.asBytes(&d2), 64);

        const gu = try allocator.alloc(u16, Mw * 2 * Kw);
        defer allocator.free(gu);
        for (gu, 0..) |*v, i| v.* = layer0.detF16Bits(0x32099, i, 1.0 / 16.0);
        const gu_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gu), 64);

        const swi_h = try allocator.alloc(u16, Mw * Kw);
        defer allocator.free(swi_h);
        for (0..Mw) |m_i| {
            for (0..Kw) |c_i| {
                const g = layer0.f16BitsToF64(gu[m_i * (2 * Kw) + c_i]);
                const u = layer0.f16BitsToF64(gu[m_i * (2 * Kw) + Kw + c_i]);
                const y = (std.math.tanh(g / cfg.mlp_gate_softcap) * cfg.mlp_gate_softcap) *
                    (1.0 / (1.0 + @exp(-g))) *
                    (std.math.tanh(u / cfg.mlp_up_softcap) * cfg.mlp_up_softcap);
                swi_h[m_i * Kw + c_i] = layer0.f64ToF16Bits(y);
            }
        }

        const rids2 = try allocator.alloc(u32, Mw);
        defer allocator.free(rids2);
        @memset(rids2, 0);
        const rids2_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rids2), 64);
        const srt2_s = try arena.alloc(Mw * @sizeOf(i32), 64);
        const cta2_s = try arena.alloc(2 * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const ncta2_s = try arena.alloc(@sizeOf(u32), 64);
        const xi8_2_s = try arena.alloc(Mw * Kw, 64);
        const xsc_2_s = try arena.alloc(Mw * @sizeOf(f32), 64);
        const out2_s = try arena.alloc(Mw * Rw * @sizeOf(u16), 64);

        const sa2 = abi.Hix2MoeSortTilesArgs{ .router_ids_va = rids2_s.va, .sorted_ids_va = srt2_s.va, .cta_info_va = cta2_s.va, .num_ctas_va = ncta2_s.va, .m_tokens = Mw, .top_k = 1, .expert_mod = 1, .tile_bm = 32 };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa2), null);
        const fw2_a = abi.Hix2MoeFwhtI8Args{ .x_va = gu_s.va, .experts_desc_va = d2_s.va, .router_ids_va = rids2_s.va, .out_i8_va = xi8_2_s.va, .out_sc_va = xsc_2_s.va, .pairs = Mw, .x_src_div = 1, .expert_mod = 1, .k_len = Kw, .k_pad = Kw, .use_swiglu = 1, .gate_cap = cfg.mlp_gate_softcap, .up_cap = cfg.mlp_up_softcap };
        try device.submitKernel(q, k.moe_fwht_i8_prefill, .{ Mw, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2_a), null);
        const nt2 = (d2.c3 + 511) / 512 + (d2.c4 + 511) / 512 + (d2.c2 + 511) / 512;
        const mm2_a = abi.Hix2MoePrefillA8Args{ .x_i8_va = xi8_2_s.va, .x_sc_va = xsc_2_s.va, .sorted_ids_va = srt2_s.va, .cta_info_va = cta2_s.va, .num_ctas_va = ncta2_s.va, .experts_desc_va = d2_s.va, .out_f16_va = out2_s.va, .pairs = Mw, .x_src_div = 1, .out_stride = Rw, .expert_mod = 1 };
        try device.submitKernel(q, k.moe_prefill_a8_v8, .{ 2, nt2, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const got2 = try allocator.alloc(u16, Mw * Rw);
        defer allocator.free(got2);
        try arena.copyOut(device, std.mem.sliceAsBytes(got2), out2_s);
        const ref2 = try allocator.alloc(u16, Mw * Rw);
        defer allocator.free(ref2);
        try hi2.evalHi2GemvCpuF64(allocator, s2_in, swi_h, Mw, Kw, 0, 0, abi.HIX2_SEED_COL, ref2);
        const g2_f = try allocator.alloc(f32, Mw * Rw);
        defer allocator.free(g2_f);
        const r2_f = try allocator.alloc(f32, Mw * Rw);
        defer allocator.free(r2_f);
        for (0..Mw * Rw) |i| {
            g2_f[i] = @floatCast(layer0.f16BitsToF64(got2[i]));
            r2_f[i] = @floatCast(layer0.f16BitsToF64(ref2[i]));
        }
        const st2 = layer0.compareF32(g2_f, r2_f);
        if (st2.rel_l2 > 3.5e-2) {
            try out.print("FAIL hi2_prefill_a8_v8 w2+swiglu: rel_l2={e:.3} max_abs={e:.3}\n", .{ st2.rel_l2, st2.max_abs });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a8_v8 w2+swiglu (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mw, Rw, Kw, st2.rel_l2, st2.max_abs });
    }

    // Routed multi-expert exact CPU-A8 oracle test (top_k=8, expert_mod=16, x_src_div=8)
    {
        const mark3 = arena.mark();
        defer arena.reset(mark3);
        const Mr: usize = 4;
        const Tk: usize = 8;
        const Em: usize = 16;
        const Pr: usize = Mr * Tk;
        const Kr: usize = 512;
        const Rr: usize = 512;

        var exp_codes: [Em][]u32 = undefined;
        var exp_offs: [Em][]u32 = undefined;
        var exp_rs: [Em][]u16 = undefined;
        var exp_nb: [Em][]u8 = undefined;
        var exp_cs: [Em][]u16 = undefined;
        var exp_reps: [Em]hi2.RepackedSlice = undefined;
        var exp_descs: [Em]abi.Hix2Hi2ExpertDesc = undefined;

        for (0..Em) |ei| {
            try layer0.buildSynthHi2Matrix(allocator, Rr, Kr, 0x9933 + ei * 37, &exp_codes[ei], &exp_offs[ei], &exp_rs[ei], &exp_nb[ei], &exp_cs[ei]);
            const raw_e = hi2.RawHi2Tensor{
                .r_total = Rr,
                .k_pad = Kr,
                .codes = exp_codes[ei],
                .code_off = exp_offs[ei],
                .row_scale = exp_rs[ei],
                .row_nbits = exp_nb[ei],
                .col_scale = exp_cs[ei],
                .cb2 = hi2.GAUSS_LM_2,
                .cb3 = hi2.GAUSS_LM_3,
                .cb4 = hi2.GAUSS_LM_4,
            };
            exp_reps[ei] = try hi2.repackHi2Slice(allocator, raw_e);
            const rep_e = &exp_reps[ei];
            exp_descs[ei] = abi.Hix2Hi2ExpertDesc{
                .w_i3_va = if (rep_e.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i3), 64)).va else 0,
                .w_i4_va = if (rep_e.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i4), 64)).va else 0,
                .w_i2_va = if (rep_e.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i2), 64)).va else 0,
                .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_scale_sorted), 64)).va,
                .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_id), 64)).va,
                .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.inv_col_scale.?), 64)).va,
                .cb2_va = 0,
                .cb4_va = 0,
                .w_i3_i8_va = 0,
                .w_i4_i8_va = 0,
                .w_i2_i8_va = 0,
                .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_scale_i8), 64)).va,
                .cb3_pack = rep_e.cb3_pack,
                .cb2_i8 = rep_e.cb2_i8,
                .cb3_i8 = rep_e.cb3_i8,
                .cb4_i8 = rep_e.cb4_i8,
                .r_total = rep_e.r_total,
                .c3 = rep_e.c3,
                .c4 = rep_e.c4,
                .c2 = rep_e.c2,
                .k_pad = rep_e.k_pad,
            };
        }
        defer for (0..Em) |ei| {
            exp_reps[ei].deinit();
            allocator.free(exp_codes[ei]);
            allocator.free(exp_offs[ei]);
            allocator.free(exp_rs[ei]);
            allocator.free(exp_nb[ei]);
            allocator.free(exp_cs[ei]);
        };

        const descs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(&exp_descs), 64);
        const xr = try allocator.alloc(u16, Mr * Kr);
        defer allocator.free(xr);
        for (xr, 0..) |*v, i| v.* = layer0.detF16Bits(0x32101, i, 1.0 / 32.0);
        const xr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(xr), 64);

        const ridsr = try allocator.alloc(u32, Pr);
        defer allocator.free(ridsr);
        for (ridsr, 0..) |*rid, p| rid.* = @intCast((p * 5 + 3) % 128);
        const ridsr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ridsr), 64);

        const srtr_s = try arena.alloc(Pr * @sizeOf(i32), 64);
        const max_ctas_r: u32 = (Pr + 31) / 32 + Em;
        const ctar_s = try arena.alloc(max_ctas_r * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const nctar_s = try arena.alloc(@sizeOf(u32), 64);
        const xi8r_s = try arena.alloc(Pr * Kr, 64);
        const xscr_s = try arena.alloc(Pr * @sizeOf(f32), 64);
        const outr_s = try arena.alloc(Pr * Rr * @sizeOf(u16), 64);

        const sar = abi.Hix2MoeSortTilesArgs{ .router_ids_va = ridsr_s.va, .sorted_ids_va = srtr_s.va, .cta_info_va = ctar_s.va, .num_ctas_va = nctar_s.va, .m_tokens = Mr, .top_k = Tk, .expert_mod = Em, .tile_bm = 32 };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sar), null);
        const fwr = abi.Hix2MoeFwhtI8Args{ .x_va = xr_s.va, .experts_desc_va = descs_s.va, .router_ids_va = ridsr_s.va, .out_i8_va = xi8r_s.va, .out_sc_va = xscr_s.va, .pairs = Pr, .x_src_div = Tk, .expert_mod = Em, .k_len = Kr, .k_pad = Kr, .use_swiglu = 0, .gate_cap = 0.0, .up_cap = 0.0 };
        try device.submitKernel(q, k.moe_fwht_i8_prefill, .{ Pr, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fwr), null);
        var max_nt: u32 = 0;
        for (exp_descs) |ed| {
            const nt_e = (ed.c3 + 511) / 512 + (ed.c4 + 511) / 512 + (ed.c2 + 511) / 512;
            if (nt_e > max_nt) max_nt = nt_e;
        }
        const mmr = abi.Hix2MoePrefillA8Args{ .x_i8_va = xi8r_s.va, .x_sc_va = xscr_s.va, .sorted_ids_va = srtr_s.va, .cta_info_va = ctar_s.va, .num_ctas_va = nctar_s.va, .experts_desc_va = descs_s.va, .out_f16_va = outr_s.va, .pairs = Pr, .x_src_div = Tk, .out_stride = Rr, .expert_mod = Em };
        try device.submitKernel(q, k.moe_prefill_a8_v8, .{ max_ctas_r, max_nt, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mmr), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const gotr = try allocator.alloc(u16, Pr * Rr);
        defer allocator.free(gotr);
        try arena.copyOut(device, std.mem.sliceAsBytes(gotr), outr_s);

        // Exact CPU A8 oracle matching inv_col_scale(f16) + FWHT128 + INT8 codebook/activation
        const row_codes = try allocator.alloc(u8, Kr);
        defer allocator.free(row_codes);
        const rot_buf = try allocator.alloc(f64, Kr);
        defer allocator.free(rot_buf);
        const xq_buf = try allocator.alloc(i32, Kr);
        defer allocator.free(xq_buf);
        const gotr_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(gotr_f);
        const refr_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(refr_f);

        var cb_i8_vals: [3][16]i32 = undefined;
        for ([_]usize{ 2, 3, 4 }, 0..) |nb_cnt, bi| {
            const len: usize = @as(usize, 1) << @intCast(nb_cnt);
            const cb_sl: []const u16 = switch (nb_cnt) {
                2 => &hi2.GAUSS_LM_2,
                3 => &hi2.GAUSS_LM_3,
                4 => &hi2.GAUSS_LM_4,
                else => unreachable,
            };
            var ma: f64 = 1.0e-8;
            for (0..len) |ci| ma = @max(ma, @abs(layer0.f16BitsToF64(cb_sl[ci])));
            for (0..len) |ci| {
                const qv = std.math.clamp(@round((layer0.f16BitsToF64(cb_sl[ci]) / ma) * 127.0), -127.0, 127.0);
                cb_i8_vals[bi][ci] = @intFromFloat(qv);
            }
        }

        const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
        for (0..Pr) |p| {
            const xrow = p / Tk;
            const eid = ridsr[p] % Em;
            const ics = exp_reps[eid].inv_col_scale.?;
            for (0..(Kr / 128)) |t| {
                var tile: [128]f64 = undefined;
                for (0..128) |j| {
                    const c: u32 = @intCast(t * 128 + j);
                    const h = (abi.HIX2_SEED_COL ^ c) *% abi.HIX2_HASH_MUL;
                    const sgn: f64 = if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
                    tile[j] = layer0.f16BitsToF64(xr[xrow * Kr + c]) * layer0.f16BitsToF64(ics[c]) * sgn;
                }
                var step: usize = 1;
                while (step < 128) : (step <<= 1) {
                    var i_b: usize = 0;
                    while (i_b < 128) : (i_b += step * 2) {
                        for (0..step) |kj| {
                            const va = tile[i_b + kj];
                            const vb = tile[i_b + kj + step];
                            tile[i_b + kj] = va + vb;
                            tile[i_b + kj + step] = va - vb;
                        }
                    }
                }
                for (0..128) |j| rot_buf[t * 128 + j] = tile[j] * inv_sqrt128;
            }
            var am: f64 = 0.0;
            for (rot_buf) |rv| am = @max(am, @abs(rv));
            const inv_x: f64 = if (am > 0.0) 127.0 / am else 0.0;
            const xsc: f64 = am / 127.0;
            for (rot_buf, 0..) |rv, c| {
                xq_buf[c] = @intFromFloat(std.math.clamp(@round(rv * inv_x), -127.0, 127.0));
            }

            const rep_e = &exp_reps[eid];
            for (0..Rr) |sr| {
                const orig_r = rep_e.row_id[sr];
                const nb = exp_nb[eid][orig_r];
                const bi: usize = @intCast(nb - 2);
                const ws_o = exp_offs[eid][orig_r];
                const we_o = exp_offs[eid][orig_r + 1];
                try hi2.unpackCodesV4(exp_codes[eid][ws_o..we_o], nb, row_codes);
                var acc: i32 = 0;
                for (0..Kr) |c| acc += xq_buf[c] * cb_i8_vals[bi][row_codes[c]];
                const out_v: f16 = @floatCast(@as(f64, @floatFromInt(acc)) * (@as(f64, rep_e.row_scale_i8[sr]) * xsc));
                const idx = p * Rr + orig_r;
                refr_f[idx] = @floatCast(out_v);
                gotr_f[idx] = @floatCast(layer0.f16BitsToF64(gotr[idx]));
            }
        }
        const st_r = layer0.compareF32(gotr_f, refr_f);
        if (st_r.rel_l2 > 2.5e-3) {
            try out.print("FAIL hi2_prefill_a8_v8 routed CPU-A8 (M={d}, top_k={d}, emod={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mr, Tk, Em, st_r.rel_l2, st_r.max_abs });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a8_v8 routed CPU-A8 (M={d}, top_k={d}, emod={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mr, Tk, Em, Rr, Kr, st_r.rel_l2, st_r.max_abs });
    }
    try out.flush();
}

// ---------------------------------------------------------------------------
// Chunked 48-Visit Prefill Execution Engine
// ---------------------------------------------------------------------------

pub const ConvStateSnapshot = struct {
    k_states: [PagerMod.NUM_VISITS][]u8,
    v_states: [PagerMod.NUM_VISITS][]u8,
    attn_states: [PagerMod.NUM_VISITS][]u8,
    mlp_states: [PagerMod.NUM_VISITS][]u8,

    pub fn init(allocator: std.mem.Allocator, m: *const decode.MegaModel) !ConvStateSnapshot {
        var snap: ConvStateSnapshot = undefined;
        var inited: usize = 0;
        errdefer {
            for (0..inited) |v| {
                allocator.free(snap.k_states[v]);
                allocator.free(snap.v_states[v]);
                allocator.free(snap.attn_states[v]);
                allocator.free(snap.mlp_states[v]);
            }
        }
        for (0..PagerMod.NUM_VISITS) |v| {
            snap.k_states[v] = try allocator.alloc(u8, m.pager.k_state_slices[v].size);
            snap.v_states[v] = try allocator.alloc(u8, m.pager.v_state_slices[v].size);
            snap.attn_states[v] = try allocator.alloc(u8, m.pager.attn_state_slices[v].size);
            snap.mlp_states[v] = try allocator.alloc(u8, m.pager.mlp_state_slices[v].size);
            inited = v + 1;
        }
        return snap;
    }

    pub fn deinit(self: *ConvStateSnapshot, allocator: std.mem.Allocator) void {
        for (0..PagerMod.NUM_VISITS) |v| {
            allocator.free(self.k_states[v]);
            allocator.free(self.v_states[v]);
            allocator.free(self.attn_states[v]);
            allocator.free(self.mlp_states[v]);
        }
    }

    pub fn save(self: *ConvStateSnapshot, m: *const decode.MegaModel) !void {
        for (0..PagerMod.NUM_VISITS) |v| {
            try m.arena.copyOut(m.device, self.k_states[v], m.pager.k_state_slices[v]);
            try m.arena.copyOut(m.device, self.v_states[v], m.pager.v_state_slices[v]);
            try m.arena.copyOut(m.device, self.attn_states[v], m.pager.attn_state_slices[v]);
            try m.arena.copyOut(m.device, self.mlp_states[v], m.pager.mlp_state_slices[v]);
        }
    }

    pub fn restore(self: *const ConvStateSnapshot, m: *decode.MegaModel) !void {
        for (0..PagerMod.NUM_VISITS) |v| {
            try m.arena.copyIn(m.device, m.pager.k_state_slices[v], self.k_states[v]);
            try m.arena.copyIn(m.device, m.pager.v_state_slices[v], self.v_states[v]);
            try m.arena.copyIn(m.device, m.pager.attn_state_slices[v], self.attn_states[v]);
            try m.arena.copyIn(m.device, m.pager.mlp_state_slices[v], self.mlp_states[v]);
        }
    }
};

fn runPrefillChunkCore(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    tok_va: u64,
    pos: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
) !void {
    return runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        0,
        tok_va,
        pos,
        cur_m,
        capture_last,
        want_last_taps,
        verify_all_logits,
        verify_all_taps,
        0,
        0,
        0,
        .{},
        pos,
    );
}

const PrefillLoopState = struct {
    n_blocks: u32 = 0,
    n_pre: u32 = 0,
    n_prev: u32 = 0,
};

fn adjustedVisitDesc(m: *const decode.MegaModel, v: usize, seq_idx: usize, kv_ch: usize) abi.Hix2VisitDesc {
    _ = kv_ch;
    var vis = m.visit_descs[v];
    vis.block_table_va = m.pager.blockTableVaForSeq(v, seq_idx);
    vis.k_state_va = m.pager.kStateVaForSeq(v, seq_idx);
    vis.v_state_va = m.pager.vStateVaForSeq(v, seq_idx);
    vis.attn_state_va = m.pager.attnStateVaForSeq(v, seq_idx);
    vis.mlp_state_va = m.pager.mlpStateVaForSeq(v, seq_idx);
    return vis;
}

fn submitVisitStageAandB(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_taps: bool,
    lst: *PrefillLoopState,
) !void {
    const H = cfg.hidden_size;
    const nh = m.num_heads;
    const nkv = m.num_kv_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const cur_m_u32: u32 = @intCast(cur_m);
    const bs_stride: u32 = @intCast(ws.max_chunk * H);
    const h_grid: u32 = (H + 255) / 256;
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = adjustedVisitDesc(m, v, 0, kv_ch);

    if (v == cfg.loop_start) {
        lst.n_pre = lst.n_blocks;
        const cp = CopyF32Args{ .src_va = ws.hidden_s.va, .dst_va = ws.pre_hidden_s.va, .count = cur_m_u32 * H };
        try m.device.submitKernel(q, k.copy_f32, .{ (cp.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp), null);
    }
    if (ve.has_msgs and ve.layer_idx == cfg.loop_start) {
        lst.n_prev = if (lst.n_blocks > lst.n_pre + 1) (lst.n_blocks - lst.n_pre - 1) else 0;
        const cp_prev = CopyF32Args{ .src_va = ws.hidden_s.va, .dst_va = ws.prev_hidden_s.va, .count = cur_m_u32 * H };
        try m.device.submitKernel(q, k.copy_f32, .{ (cp_prev.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_prev), null);

        for (0..lst.n_prev) |b| {
            const b_off = @as(u64, lst.n_pre + 1 + @as(u32, @intCast(b))) * bs_stride * @sizeOf(f32);
            const d_off = @as(u64, b) * bs_stride * @sizeOf(f32);
            const cp_b = CopyF32Args{ .src_va = ws.block_states_s.va + b_off, .dst_va = ws.prev_blocks_s.va + d_off, .count = cur_m_u32 * H };
            try m.device.submitKernel(q, k.copy_f32, .{ (cp_b.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_b), null);
        }

        const cp_hid = CopyF32Args{ .src_va = ws.pre_hidden_s.va, .dst_va = ws.hidden_s.va, .count = cur_m_u32 * H };
        try m.device.submitKernel(q, k.copy_f32, .{ (cp_hid.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_hid), null);
        lst.n_blocks = lst.n_pre;
    }

    if (ve.tap_slot != abi.HIX2_TAP_NONE) {
        if (verify_all_taps) {
            for (0..cur_m) |ti| {
                const cap = CaptureTapArgs{
                    .src_f32_va = ws.hidden_s.va + @as(u64, ti) * H * @sizeOf(f32),
                    .dst_bf16_va = ws.verify_taps_s.va + (@as(u64, ti) * NUM_TAPS + ve.tap_slot) * H * @sizeOf(u16),
                    .hidden_size = H,
                };
                try m.device.submitKernel(q, k.capture_tap_bf16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cap), null);
            }
        } else if (capture_last and want_last_taps) {
            const cap = CaptureTapArgs{
                .src_f32_va = ws.hidden_s.va + @as(u64, cur_m - 1) * H * @sizeOf(f32),
                .dst_bf16_va = m.taps_bf16_slice.va + @as(u64, ve.tap_slot) * H * @sizeOf(u16),
                .hidden_size = H,
            };
            try m.device.submitKernel(q, k.capture_tap_bf16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cap), null);
        }
    }

    if (ve.has_msgs) {
        const mar = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.prev_blocks_s.va,
            .partial_va = ws.prev_hidden_s.va,
            .query_va = vis.msg_query_va,
            .norm_w_va = 0,
            .out_f32_va = ws.messages_s.va,
            .out_f16_va = 0,
            .m_tokens = cur_m_u32,
            .n_blocks = lst.n_prev,
            .num_queries = 4,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.attn_res, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar), null);
    }

    // Stage A
    if (ve.layer_idx == 0) {
        const l0n = abi.Hix2PrefillFinalNormArgs{
            .in_f32_va = ws.hidden_s.va,
            .norm_w_va = lay.attn_norm_w_va,
            .out_f16_va = ws.hq_s.va,
            .tap_bf16_va = 0,
            .hidden_size = H,
            .write_tap = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.final_norm_tap, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&l0n), null);
    } else {
        const g_ar: u32 = if (lay.is_sliding != 0) 1 else 3;
        const aar = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va,
            .partial_va = ws.hidden_s.va,
            .query_va = lay.attn_ar_q_va,
            .norm_w_va = if (ve.has_msgs) 0 else lay.attn_norm_w_va,
            .out_f32_va = ws.ar_qkv_s.va,
            .out_f16_va = if (ve.has_msgs) 0 else ws.hq_s.va,
            .m_tokens = cur_m_u32,
            .n_blocks = lst.n_blocks,
            .num_queries = g_ar,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.attn_res, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&aar), null);

        if (ve.has_msgs) {
            const prep = abi.Hix2PrefillMsgPrepArgs{
                .ar_qkv_va = ws.ar_qkv_s.va,
                .messages_va = ws.messages_s.va,
                .out_cat_va = ws.cat_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .num_streams = 3,
                .is_sliding = lay.is_sliding,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(q, k.msg_gate_prep, .{ cur_m_u32, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep), null);

            var wd_segs: [3]abi.Hix2DenseGemmSeg = undefined;
            for (0..3) |s_i| {
                wd_segs[s_i] = .{
                    .x_va = ws.cat_s.va + @as(u64, s_i) * cur_m * (2 * H) * @sizeOf(u16),
                    .w_va = lay.qkv_msg_wd_va + @as(u64, s_i) * cfg.loop_gate_rank * (2 * H) * @sizeOf(u16),
                    .out_va = ws.msg_glow_s.va + @as(u64, s_i) * cur_m * cfg.loop_gate_rank * @sizeOf(f32),
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = cfg.loop_gate_rank,
                    .ldx = 2 * H,
                    .ldo = cfg.loop_gate_rank,
                    .out_f32 = 1,
                };
            }
            try submitDenseGemm(m.device, q, k, cur_m_u32, 2 * H, &wd_segs, true);

            const mix = abi.Hix2PrefillMsgMixArgs{
                .ar_qkv_va = ws.ar_qkv_s.va,
                .messages_va = ws.messages_s.va,
                .g_low_va = ws.msg_glow_s.va,
                .w_forget_va = lay.qkv_msg_wf_va,
                .w_msg_va = lay.qkv_msg_wg_va,
                .norm_w_va = lay.attn_norm_w_va,
                .out_f16_va = ws.hq_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .gate_rank = cfg.loop_gate_rank,
                .num_streams = 3,
                .is_sliding = lay.is_sliding,
                .rms_eps = cfg.rms_norm_eps,
            };
            try m.device.submitKernel(q, k.msg_gate_mix_norm, .{ cur_m_u32, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix), null);
        }
    }

    // Stage B: Multi-Segment Dense FP16 Projections
    const one_stream = (lay.is_sliding != 0) and !ve.has_msgs;
    const hq_ptr = ws.hq_s.va;
    const hk_ptr = if (one_stream) ws.hq_s.va else (ws.hq_s.va + @as(u64, cur_m) * H * @sizeOf(u16));
    const hv_ptr = if (one_stream) ws.hq_s.va else (ws.hq_s.va + 2 * @as(u64, cur_m) * H * @sizeOf(u16));

    const b_segs = [_]abi.Hix2DenseGemmSeg{
        .{ .x_va = hq_ptr, .w_va = lay.w_q_va, .out_va = ws.q_raw_s.va, .g_begin = 0, .g_end = 0, .n_rows = q_ch, .ldx = H, .ldo = q_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = lay.w_gate_va, .out_va = ws.gate_raw_s.va, .g_begin = 0, .g_end = 0, .n_rows = q_ch, .ldx = H, .ldo = q_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = lay.w_rel_va, .out_va = ws.rel_raw_s.va, .g_begin = 0, .g_end = 0, .n_rows = nh * cfg.d_rel, .ldx = H, .ldo = nh * cfg.d_rel, .out_f32 = 0 },
        .{ .x_va = hk_ptr, .w_va = lay.w_k_va, .out_va = ws.k_raw_s.va, .g_begin = 0, .g_end = 0, .n_rows = kv_ch, .ldx = H, .ldo = kv_ch, .out_f32 = 0 },
        .{ .x_va = hv_ptr, .w_va = lay.w_v_va, .out_va = ws.v_raw_s.va, .g_begin = 0, .g_end = 0, .n_rows = kv_ch, .ldx = H, .ldo = kv_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = lay.w_sink_va, .out_va = ws.sinks_s.va, .g_begin = 0, .g_end = 0, .n_rows = nh, .ldx = H, .ldo = nh, .out_f32 = 1 },
    };
    try submitDenseGemm(m.device, q, k, cur_m_u32, H, &b_segs, false);

    if (lay.is_sliding == 0) {
        const dyn_segs = [_]abi.Hix2DenseGemmSeg{
            .{ .x_va = hk_ptr, .w_va = lay.w_dyn_k_va, .out_va = ws.dyn_k_s.va, .g_begin = 0, .g_end = 0, .n_rows = nkv * 4, .ldx = H, .ldo = nkv * 4, .out_f32 = 1 },
            .{ .x_va = hv_ptr, .w_va = lay.w_dyn_v_va, .out_va = ws.dyn_v_s.va, .g_begin = 0, .g_end = 0, .n_rows = nkv * 4, .ldx = H, .ldo = nkv * 4, .out_f32 = 1 },
        };
        try submitDenseGemm(m.device, q, k, cur_m_u32, H, &dyn_segs, true);
    }
}

fn submitVisitPreD1(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    v: usize,
    pos_u32: u32,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_taps: bool,
    lst: *PrefillLoopState,
) !void {
    const H = cfg.hidden_size;
    const nh = m.num_heads;
    const nkv = m.num_kv_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const cur_m_u32: u32 = @intCast(cur_m);
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);

    try submitVisitStageAandB(m, ws, q, k, v, cur_m, capture_last, want_last_taps, verify_all_taps, lst);

    // Stage C1: Paged KV Prep + State Commit
    const kp = abi.Hix2PrefillKvPrepArgs{
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .k_state_va = vis.k_state_va,
        .v_state_va = vis.v_state_va,
        .k_w_va = lay.k_conv_w_va,
        .v_w_va = lay.v_conv_w_va,
        .dyn_k_va = ws.dyn_k_s.va,
        .dyn_v_va = ws.dyn_v_s.va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = vis.block_table_va,
        .m_tokens = cur_m_u32,
        .num_kv_heads = nkv,
        .head_dim = D,
        .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
        .seq_pos_start = pos_u32,
        .window = ve.window,
        .kv_mode = @intFromEnum(kv_mode),
        .block_size = PagerMod.BLOCK_SIZE,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rms_eps = cfg.rms_norm_eps,
    };
    try m.device.submitKernel(q, k.kv_prep_paged, .{ nkv, cur_m_u32, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null);

    const kvc = abi.Hix2PrefillKvStateCommitArgs{
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .k_state_va = vis.k_state_va,
        .v_state_va = vis.v_state_va,
        .m_tokens = cur_m_u32,
        .num_kv_heads = nkv,
        .head_dim = D,
        .pad = 0,
    };
    try m.device.submitKernel(q, k.kv_state_commit, .{ nkv, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kvc), null);

    // Stage C2+C3: Tiled FlashAttention (Infinity Cache L3 Split-KV for long full-attention contexts)
    const q_tiles: u32 = (cur_m_u32 + 15) / 16;
    const l3_cfg = computePrefillL3Splits(pos_u32, cur_m_u32, ve.window, nkv, m.mega_ctas);
    if (l3_cfg.num_splits == 1) {
        const at_args = abi.Hix2PrefillAttnArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .sinks_va = ws.sinks_s.va,
            .gate_raw_va = ws.gate_raw_s.va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = vis.block_table_va,
            .out_va = ws.attn_out_s.va,
            .m_tokens = cur_m_u32,
            .seq_pos_start = pos_u32,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = ve.window,
            .kv_mode = @intFromEnum(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            .out_stride = q_ch,
            .pad = 0,
        };
        const attn_k = if (kv_mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
        try m.device.submitKernel(q, attn_k, .{ q_tiles, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at_args), null);
    } else {
        const sp_args = abi.Hix2PrefillAttnSplitArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .sinks_va = ws.sinks_s.va,
            .gate_raw_va = ws.gate_raw_s.va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = vis.block_table_va,
            .out_va = ws.attn_out_s.va,
            .split_o_va = ws.split_o_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .m_tokens = cur_m_u32,
            .seq_pos_start = pos_u32,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = ve.window,
            .kv_mode = @intFromEnum(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            .out_stride = q_ch,
            .num_splits = l3_cfg.num_splits,
            .tiles_per_split = l3_cfg.tiles_per_split,
            .pad = 0,
        };
        const split_k = if (kv_mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
        try m.device.submitKernel(q, split_k, .{ q_tiles, nkv, l3_cfg.num_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_args), null);

        const cb_args = abi.Hix2PrefillAttnCombineArgs{
            .split_o_va = ws.split_o_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .sinks_va = ws.sinks_s.va,
            .gate_raw_va = ws.gate_raw_s.va,
            .out_va = ws.attn_out_s.va,
            .m_tokens = cur_m_u32,
            .num_heads = nh,
            .head_dim = D,
            .num_splits = l3_cfg.num_splits,
            .out_stride = q_ch,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.attn_l3_combine, .{ cur_m_u32, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_args), null);
    }

    // Stage D1: O_proj
    const o_seg = [_]abi.Hix2DenseGemmSeg{
        .{ .x_va = ws.attn_out_s.va, .w_va = lay.w_o_va, .out_va = ws.o_out_s.va, .g_begin = 0, .g_end = 0, .n_rows = H, .ldx = q_ch, .ldo = H, .out_f32 = 0 },
    };
    try submitDenseGemm(m.device, q, k, cur_m_u32, q_ch, &o_seg, false);
}

fn submitVisitD2ToE(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    seq_idx: usize,
    v: usize,
    pos_u32: u32,
    cur_m: usize,
    lst: *PrefillLoopState,
) !void {
    const H = cfg.hidden_size;
    const kv_ch = m.num_kv_heads * cfg.head_dim;
    const cur_m_u32: u32 = @intCast(cur_m);
    const bs_stride: u32 = @intCast(ws.max_chunk * H);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (cur_m_u32 + 31) / 32;
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);

    // Stage D2: post_attn_sconv + block boundary + residual
    const scr = abi.Hix2PrefillSconvResArgs{
        .o_out_va = ws.o_out_s.va,
        .attn_state_va = vis.attn_state_va,
        .conv_w_va = lay.post_attn_conv_w_va,
        .post_attn_va = ws.post_attn_s.va,
        .hidden_va = ws.hidden_s.va,
        .residual_va = ws.residual_s.va,
        .block_states_va = ws.block_states_s.va,
        .m_tokens = cur_m_u32,
        .hidden_size = H,
        .seq_pos_start = pos_u32,
        .is_boundary = lay.is_boundary,
        .n_blocks = lst.n_blocks,
        .block_stride_elems = bs_stride,
    };
    try m.device.submitKernel(q, k.sconv_residual, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null);
    const scom = SconvCommitArgs{ .src_f16_va = ws.o_out_s.va, .state_f32_va = vis.attn_state_va, .m_tokens = cur_m_u32, .hidden_size = H };
    try m.device.submitKernel(q, k.sconv_state_commit_f16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scom), null);

    if (lay.is_boundary != 0) lst.n_blocks += 1;
    try submitVisitD3ToMoE(m, ws, q, k, v, cur_m, lst.n_blocks);
}

fn submitVisitD3AndRouter(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    cur_m: usize,
    n_blocks: u32,
) !void {
    const H = cfg.hidden_size;
    const top_k = cfg.num_experts_per_tok;
    const cur_m_u32: u32 = @intCast(cur_m);
    const bs_stride: u32 = @intCast(ws.max_chunk * H);
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const partial_va = ws.residual_s.va;

    // Stage D3
    const mar_d3 = abi.Hix2PrefillAttnResArgs{
        .block_states_va = ws.block_states_s.va,
        .partial_va = partial_va,
        .query_va = lay.mlp_ar_q_va,
        .norm_w_va = if (ve.has_msgs) 0 else lay.post_attn_norm_w_va,
        .out_f32_va = ws.ar_qkv_s.va,
        .out_f16_va = if (ve.has_msgs) 0 else ws.ln2_s.va,
        .m_tokens = cur_m_u32,
        .n_blocks = n_blocks,
        .num_queries = 1,
        .hidden_size = H,
        .block_stride_elems = bs_stride,
        .tok_stride_elems = H,
        .eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try m.device.submitKernel(q, k.attn_res, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar_d3), null);

    if (ve.has_msgs) {
        const m3_va = ws.messages_s.va + 3 * @as(u64, cur_m) * H * @sizeOf(f32);
        const prep_m = abi.Hix2PrefillMsgPrepArgs{
            .ar_qkv_va = ws.ar_qkv_s.va,
            .messages_va = m3_va,
            .out_cat_va = ws.cat_s.va,
            .m_tokens = cur_m_u32,
            .hidden_size = H,
            .num_streams = 1,
            .is_sliding = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.msg_gate_prep, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep_m), null);

        const mwd_seg = [_]abi.Hix2DenseGemmSeg{
            .{ .x_va = ws.cat_s.va, .w_va = lay.mlp_msg_wd_va, .out_va = ws.msg_glow_s.va, .g_begin = 0, .g_end = 0, .n_rows = cfg.loop_gate_rank, .ldx = 2 * H, .ldo = cfg.loop_gate_rank, .out_f32 = 1 },
        };
        try submitDenseGemm(m.device, q, k, cur_m_u32, 2 * H, &mwd_seg, true);

        const mix_m = abi.Hix2PrefillMsgMixArgs{
            .ar_qkv_va = ws.ar_qkv_s.va,
            .messages_va = m3_va,
            .g_low_va = ws.msg_glow_s.va,
            .w_forget_va = lay.mlp_msg_wf_va,
            .w_msg_va = lay.mlp_msg_wg_va,
            .norm_w_va = lay.post_attn_norm_w_va,
            .out_f16_va = ws.ln2_s.va,
            .m_tokens = cur_m_u32,
            .hidden_size = H,
            .gate_rank = cfg.loop_gate_rank,
            .num_streams = 1,
            .is_sliding = 0,
            .rms_eps = cfg.rms_norm_eps,
        };
        try m.device.submitKernel(q, k.msg_gate_mix_norm, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix_m), null);
    }

    // Stage D4: Router
    const rtr = abi.Hix2RouterPrefillArgs{
        .x_va = ws.ln2_s.va,
        .w_router_va = lay.w_router_va,
        .bias_va = lay.router_bias_va,
        .out_ids_va = ws.router_ids_s.va,
        .out_weights_va = ws.router_wts_s.va,
        .m_tokens = cur_m_u32,
        .hidden_size = H,
        .num_experts = cfg.n_routed_experts,
        .top_k = top_k,
        .route_scale = cfg.route_scale,
        .pad = 0,
    };
    try m.device.submitKernel(q, k.moe_router_topk8_prefill, .{ cur_m_u32, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr), null);
}

fn submitVisitMoEA8Prefill(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    row_offset: usize,
    count: usize,
) !void {
    const H = cfg.hidden_size;
    const inter = m.inter_local;
    const top_k = cfg.num_experts_per_tok;
    const count_u32: u32 = @intCast(count);
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const emod = lay.expert_mod;

    const rids_off_va = ws.router_ids_s.va + @as(u64, row_offset) * top_k * @sizeOf(u32);
    const ln2_off_va = ws.ln2_s.va + @as(u64, row_offset) * H * @sizeOf(u16);
    const exp_out_off_va = ws.expert_outs_s.va + @as(u64, row_offset) * top_k * H * @sizeOf(u16);

    const pairs_u32: u32 = count_u32 * top_k;
    if (m.moe_prefill_fp16) {
        const moe_grp = k.moe_group orelse return error.KernelNotLoaded;
        const moe_fwht = k.moe_fwht_scale orelse return error.KernelNotLoaded;
        const hi2_moe = k.hi2_moe orelse return error.KernelNotLoaded;

        const grp_a = abi.Hix2BatchedMoeGroupArgs{
            .router_ids_va = rids_off_va,
            .active_experts_va = ws.active_experts_s.va,
            .expert_offsets_va = ws.expert_offsets_s.va,
            .expert_pairs_va = ws.expert_pairs_s.va,
            .num_active_va = ws.num_active_s.va,
            .m_batch = count_u32,
            .top_k = top_k,
            .expert_mod = emod,
            .pad = 0,
        };
        try m.device.submitKernel(q, moe_grp, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null);

        const fw1 = abi.Hix2BatchedMoeFwhtArgs{
            .x_va = ln2_off_va,
            .experts_desc_va = lay.experts_w13_va,
            .router_ids_va = rids_off_va,
            .y_rot_va = ws.moe_x_f16_s.va,
            .pairs = pairs_u32,
            .x_src_div = top_k,
            .expert_mod = emod,
            .k_len = H,
            .k_pad = H,
            .use_swiglu = 0,
            .gate_cap = cfg.mlp_gate_softcap,
            .up_cap = cfg.mlp_up_softcap,
            .col_off = 0,
            .act_off = 0,
        };
        try m.device.submitKernel(q, moe_fwht, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null);

        const hm1 = abi.Hix2BatchedHi2MoeArgs{
            .x_rot_va = ws.moe_x_f16_s.va,
            .experts_desc_va = lay.experts_w13_va,
            .active_experts_va = ws.active_experts_s.va,
            .expert_offsets_va = ws.expert_offsets_s.va,
            .expert_pairs_va = ws.expert_pairs_s.va,
            .num_active_va = ws.num_active_s.va,
            .out_f16_va = ws.gu_s.va,
            .out_stride = 2 * inter,
            .max_row_tiles = ws.max_tiles_dec_w13,
            .pad0 = 0,
            .pad1 = 0,
        };
        try m.device.submitKernel(q, hi2_moe, .{ ws.max_tiles_dec_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1), null);
        if (lay.experts_w3_va != 0) {
            var hm1_w3 = hm1;
            hm1_w3.experts_desc_va = lay.experts_w3_va;
            try m.device.submitKernel(q, hi2_moe, .{ ws.max_tiles_dec_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1_w3), null);
        }

        const fw2 = abi.Hix2BatchedMoeFwhtArgs{
            .x_va = ws.gu_s.va,
            .experts_desc_va = lay.experts_w2_va,
            .router_ids_va = rids_off_va,
            .y_rot_va = ws.moe_x_f16_s.va,
            .pairs = pairs_u32,
            .x_src_div = 1,
            .expert_mod = emod,
            .k_len = inter,
            .k_pad = m.tp_k_pad,
            .use_swiglu = 1,
            .gate_cap = cfg.mlp_gate_softcap,
            .up_cap = cfg.mlp_up_softcap,
            .col_off = m.tp_col_off,
            .act_off = m.tp_act_off,
        };
        try m.device.submitKernel(q, moe_fwht, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null);

        const hm2 = abi.Hix2BatchedHi2MoeArgs{
            .x_rot_va = ws.moe_x_f16_s.va,
            .experts_desc_va = lay.experts_w2_va,
            .active_experts_va = ws.active_experts_s.va,
            .expert_offsets_va = ws.expert_offsets_s.va,
            .expert_pairs_va = ws.expert_pairs_s.va,
            .num_active_va = ws.num_active_s.va,
            .out_f16_va = exp_out_off_va,
            .out_stride = H,
            .max_row_tiles = ws.max_tiles_dec_w2,
            .pad0 = 0,
            .pad1 = 0,
        };
        try m.device.submitKernel(q, hi2_moe, .{ ws.max_tiles_dec_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm2), null);
        return;
    }

    const max_ctas: u32 = (pairs_u32 + 31) / 32 + emod;
    const sort_a = abi.Hix2MoeSortTilesArgs{
        .router_ids_va = rids_off_va,
        .sorted_ids_va = ws.sorted_ids_s.va,
        .cta_info_va = ws.cta_info_s.va,
        .num_ctas_va = ws.num_ctas_s.va,
        .m_tokens = count_u32,
        .top_k = top_k,
        .expert_mod = emod,
        .tile_bm = 32,
    };
    try m.device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_a), null);

    const fw1 = abi.Hix2MoeFwhtI8Args{
        .x_va = ln2_off_va,
        .experts_desc_va = lay.experts_w13_va,
        .router_ids_va = rids_off_va,
        .out_i8_va = ws.x_i8_s.va,
        .out_sc_va = ws.x_sc_s.va,
        .pairs = pairs_u32,
        .x_src_div = top_k,
        .expert_mod = emod,
        .k_len = H,
        .k_pad = H,
        .use_swiglu = 0,
        .gate_cap = cfg.mlp_gate_softcap,
        .up_cap = cfg.mlp_up_softcap,
        .col_off = 0,
        .act_off = 0,
    };
    try m.device.submitKernel(q, k.moe_fwht_i8_prefill, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null);

    const mm1 = abi.Hix2MoePrefillA8Args{
        .x_i8_va = ws.x_i8_s.va,
        .x_sc_va = ws.x_sc_s.va,
        .sorted_ids_va = ws.sorted_ids_s.va,
        .cta_info_va = ws.cta_info_s.va,
        .num_ctas_va = ws.num_ctas_s.va,
        .experts_desc_va = lay.experts_w13_va,
        .out_f16_va = ws.gu_s.va,
        .pairs = pairs_u32,
        .x_src_div = top_k,
        .out_stride = 2 * inter,
        .expert_mod = emod,
    };
    try m.device.submitKernel(q, k.moe_prefill_a8_v8, .{ max_ctas, ws.max_tiles_w13, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null);
    if (lay.experts_w3_va != 0) {
        var mm1_w3 = mm1;
        mm1_w3.experts_desc_va = lay.experts_w3_va;
        try m.device.submitKernel(q, k.moe_prefill_a8_v8, .{ max_ctas, ws.max_tiles_w13, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1_w3), null);
    }

    const fw2 = abi.Hix2MoeFwhtI8Args{
        .x_va = ws.gu_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .router_ids_va = rids_off_va,
        .out_i8_va = ws.x_i8_s.va,
        .out_sc_va = ws.x_sc_s.va,
        .pairs = pairs_u32,
        .x_src_div = 1,
        .expert_mod = emod,
        .k_len = inter,
        .k_pad = m.tp_k_pad,
        .use_swiglu = 1,
        .gate_cap = cfg.mlp_gate_softcap,
        .up_cap = cfg.mlp_up_softcap,
        .col_off = m.tp_col_off,
        .act_off = m.tp_act_off,
    };
    try m.device.submitKernel(q, k.moe_fwht_i8_prefill, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null);

    const mm2 = abi.Hix2MoePrefillA8Args{
        .x_i8_va = ws.x_i8_s.va,
        .x_sc_va = ws.x_sc_s.va,
        .sorted_ids_va = ws.sorted_ids_s.va,
        .cta_info_va = ws.cta_info_s.va,
        .num_ctas_va = ws.num_ctas_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .out_f16_va = exp_out_off_va,
        .pairs = pairs_u32,
        .x_src_div = 1,
        .out_stride = H,
        .expert_mod = emod,
    };
    try m.device.submitKernel(q, k.moe_prefill_a8_v8, .{ max_ctas, ws.max_tiles_w2, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null);
}

fn submitVisitD3ToMoE(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    cur_m: usize,
    n_blocks: u32,
) !void {
    try submitVisitD3AndRouter(m, ws, q, k, v, cur_m, n_blocks);
    try submitVisitMoEA8Prefill(m, ws, q, k, v, 0, cur_m);
}

fn runPrefillChunkCoreForSeq(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    tok_va: u64,
    pos: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
    vis_embeds_va: u64,
    vis_pos_va: u64,
    vis_count: u32,
    sampling: SamplingParams,
    sample_step: usize,
) !void {
    const H = cfg.hidden_size;
    const kv_ch = m.num_kv_heads * cfg.head_dim;
    const top_k = cfg.num_experts_per_tok;

    const cur_m_u32: u32 = @intCast(cur_m);
    const pos_u32: u32 = @intCast(pos);

    const emb_args = abi.Hix2PrefillEmbedArgs{
        .tokens_va = tok_va,
        .embed_table_va = m.embed_table_va,
        .embed_norm_w_va = m.state_struct.embed_norm_w_va,
        .out_hidden_va = ws.hidden_s.va,
        .m_tokens = cur_m_u32,
        .hidden_size = H,
        .rms_eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try m.device.submitKernel(q, k.embed_norm, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null);
    if (vis_count > 0) {
        const inj_k = k.vis_inject orelse return error.KernelNotLoaded;
        const inj_args = abi.Hix2VitInjectArgs{
            .vis_pos_va = vis_pos_va,
            .text_emb_va = ws.hidden_s.va,
            .vis_emb_va = vis_embeds_va,
            .num_vis_tokens = vis_count,
            .hidden_dim = H,
            .seq_len = cur_m_u32,
            .dst_is_f32 = 1,
        };
        try m.device.submitKernel(q, inj_k, .{ vis_count, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null);
    }

    var lst = PrefillLoopState{};
    const bs_stride: u32 = @intCast(ws.max_chunk * H);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (cur_m_u32 + 31) / 32;

    for (0..PagerMod.NUM_VISITS) |v| {
        const ve = PagerMod.VISIT_TABLE[v];
        const lay = &m.layer_descs[ve.layer_idx];
        const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);

        try submitVisitPreD1(m, ws, q, k, kv_mode, seq_idx, v, pos_u32, cur_m, capture_last, want_last_taps, verify_all_taps, &lst);
        try submitVisitD2ToE(m, ws, q, k, seq_idx, v, pos_u32, cur_m, &lst);

        if (k.moe_weighted_sum_f32 != null and k.sconv_residual_f32 != null and k.sconv_state_commit_f32 != null) {
            const mw = MoeWeightedSumF16Args{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .out_f16_va = ws.post_attn_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .top_k = top_k,
            };
            try m.device.submitKernel(q, k.moe_weighted_sum_f32.?, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null);

            const pmlp = abi.Hix2PrefillSconvResArgs{
                .o_out_va = ws.post_attn_s.va,
                .attn_state_va = vis.mlp_state_va,
                .conv_w_va = lay.post_mlp_conv_w_va,
                .post_attn_va = 0,
                .hidden_va = ws.residual_s.va,
                .residual_va = ws.hidden_s.va,
                .block_states_va = ws.block_states_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .seq_pos_start = pos_u32,
                .is_boundary = 0,
                .n_blocks = lst.n_blocks,
                .block_stride_elems = bs_stride,
            };
            try m.device.submitKernel(q, k.sconv_residual_f32.?, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pmlp), null);

            const pscom = SconvCommitArgs{
                .src_f16_va = ws.post_attn_s.va,
                .state_f32_va = vis.mlp_state_va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
            };
            try m.device.submitKernel(q, k.sconv_state_commit_f32.?, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscom), null);
        } else {
            const acc_args = abi.Hix2PrefillMoeAccumArgs{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .mlp_state_va = vis.mlp_state_va,
                .conv_w_va = lay.post_mlp_conv_w_va,
                .residual_va = ws.residual_s.va,
                .hidden_va = ws.hidden_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .top_k = top_k,
                .seq_pos_start = pos_u32,
            };
            try m.device.submitKernel(q, k.moe_accum, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&acc_args), null);

            const mcom = MoeCommitArgs{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .mlp_state_va = vis.mlp_state_va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .top_k = top_k,
            };
            try m.device.submitKernel(q, k.moe_state_commit, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mcom), null);
        }
    }
    const n_blocks = lst.n_blocks;

    const v_size: u32 = m.vocab_size;
    if (verify_all_logits) {
        const far = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va,
            .partial_va = ws.hidden_s.va,
            .query_va = m.final_ar_q_va,
            .norm_w_va = 0,
            .out_f32_va = ws.ar_qkv_s.va,
            .out_f16_va = 0,
            .m_tokens = cur_m_u32,
            .n_blocks = n_blocks,
            .num_queries = 1,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.attn_res, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null);

        for (0..cur_m) |ti| {
            const tap_va = if (verify_all_taps) (ws.verify_taps_s.va + (@as(u64, ti) * NUM_TAPS + 3) * H * @sizeOf(u16)) else 0;
            const fn_args = abi.Hix2PrefillFinalNormArgs{
                .in_f32_va = ws.ar_qkv_s.va + @as(u64, ti) * H * @sizeOf(f32),
                .norm_w_va = m.final_norm_w_va,
                .out_f16_va = ws.hq_s.va + @as(u64, ti) * H * @sizeOf(u16),
                .tap_bf16_va = tap_va,
                .hidden_size = H,
                .write_tap = if (verify_all_taps) 1 else 0,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(q, k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);
        }

        const lm_seg = [_]abi.Hix2DenseGemmSeg{
            .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .out_va = ws.verify_logits_s.va, .g_begin = 0, .g_end = 0, .n_rows = v_size, .ldx = H, .ldo = v_size, .out_f32 = 1 },
        };
        try submitDenseGemm(m.device, q, k, cur_m_u32, H, &lm_seg, true);

        for (0..cur_m) |ti| {
            const l_va = ws.verify_logits_s.va + @as(u64, ti) * v_size * @sizeOf(f32);
            const o_va = ws.verify_out_toks_s.va + @as(u64, ti) * @sizeOf(u32);
            const end_sig: ?*hal.Signal = if (ti + 1 == cur_m) sig else null;
            if (sampling.temperature > 0.0) {
                const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
                const s_args = abi.Hix2SampleLogitsArgs{
                    .logits_va = l_va,
                    .out_tok_va = o_va,
                    .vocab_size = v_size,
                    .top_k = sampling.top_k,
                    .softcap = SOFTCAP,
                    .temperature = sampling.temperature,
                    .top_p = sampling.top_p,
                    .rand_u01 = randU01FromSeed(sampling.seed, sample_step + ti),
                };
                try m.device.submitKernel(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig);
            } else {
                const sc_args = abi.Hix2SoftcapArgmaxArgs{
                    .logits_va = l_va,
                    .out_tok_va = o_va,
                    .vocab_size = v_size,
                    .softcap = SOFTCAP,
                };
                try m.device.submitKernel(q, k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig);
            }
        }
        try m.device.waitSignal(q, sig, 60_000_000_000);
    } else if (capture_last) {
        const last_off = @as(u64, cur_m - 1) * H * @sizeOf(f32);
        const far = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va + last_off,
            .partial_va = ws.hidden_s.va + last_off,
            .query_va = m.final_ar_q_va,
            .norm_w_va = 0,
            .out_f32_va = m.state_struct.ar_qkv_va,
            .out_f16_va = 0,
            .m_tokens = 1,
            .n_blocks = n_blocks,
            .num_queries = 1,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = 0,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null);

        const fn_args = abi.Hix2PrefillFinalNormArgs{
            .in_f32_va = m.state_struct.ar_qkv_va,
            .norm_w_va = m.final_norm_w_va,
            .out_f16_va = m.state_struct.hq_va,
            .tap_bf16_va = if (want_last_taps) (m.taps_bf16_slice.va + 3 * H * @sizeOf(u16)) else 0,
            .hidden_size = H,
            .write_tap = if (want_last_taps) 1 else 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);

        const lm = abi.Hix2DenseGemvArgs{
            .x_va = m.state_struct.hq_va,
            .w_va = m.lm_head_w_va,
            .out_f16_va = 0,
            .out_f32_va = m.out_logits_slice.va,
            .m_tokens = 1,
            .n_rows = v_size,
            .k_cols = H,
            .use_slc = 1,
        };
        try m.device.submitKernel(q, k.dense_gemv, .{ (v_size + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&lm), null);

        if (sampling.temperature > 0.0) {
            const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
            const s_args = abi.Hix2SampleLogitsArgs{
                .logits_va = m.out_logits_slice.va,
                .out_tok_va = ws.out_tok_s.va,
                .vocab_size = v_size,
                .top_k = sampling.top_k,
                .softcap = SOFTCAP,
                .temperature = sampling.temperature,
                .top_p = sampling.top_p,
                .rand_u01 = randU01FromSeed(sampling.seed, sample_step),
            };
            try m.device.submitKernel(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), sig);
        } else {
            const sc_args = abi.Hix2SoftcapArgmaxArgs{
                .logits_va = m.out_logits_slice.va,
                .out_tok_va = ws.out_tok_s.va,
                .vocab_size = v_size,
                .softcap = SOFTCAP,
            };
            try m.device.submitKernel(q, k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), sig);
        }
        try m.device.waitSignal(q, sig, 60_000_000_000);
    } else {
        try m.device.submitBarrier(q, &.{}, sig);
        try m.device.waitSignal(q, sig, 60_000_000_000);
    }
}

fn runPrefillChunkTpCore(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    tokens: []const u32,
    pos: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
) !void {
    const w: usize = @intCast(tp_group.world);
    if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
    if (models.len < w or workspaces.len < w or queues.len < w or sigs.len < w or kernels.len < w) return error.InvalidArgs;
    if (vis_count > 0 and (vis_embeds_vas == null or vis_pos_vas == null)) return error.InvalidArgs;
    const cur_m = tokens.len;
    if (cur_m == 0 or cur_m > workspaces[0].max_chunk) return error.InvalidArgs;
    if (verify_all_logits and cur_m > 8) return error.InvalidArgs;

    const H = cfg.hidden_size;
    const top_k = cfg.num_experts_per_tok;
    const cur_m_u32: u32 = @intCast(cur_m);
    const pos_u32: u32 = @intCast(pos);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (cur_m_u32 + 31) / 32;

    var o_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var post_attn_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var verify_out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var vocab_offsets: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
    var lst: [abi.HIX2_TP_MAX_WORLD]PrefillLoopState = @splat(PrefillLoopState{});

    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        try ws.arena.copyIn(m.device, ws.tokens_s, std.mem.sliceAsBytes(tokens));
        try m.syncBlockTableForSeqRange(seq_idx, pos, cur_m);

        o_out_vas[r] = ws.o_out_s.va;
        post_attn_vas[r] = ws.post_attn_s.va;
        val_vas[r] = ws.argmax_val_s.va;
        idx_vas[r] = ws.argmax_idx_s.va;
        out_tok_vas[r] = ws.out_tok_s.va;
        verify_out_tok_vas[r] = ws.verify_out_toks_s.va;
        vocab_offsets[r] = m.vocab_start;

        const emb_args = abi.Hix2PrefillEmbedArgs{
            .tokens_va = ws.tokens_s.va,
            .embed_table_va = m.embed_table_va,
            .embed_norm_w_va = m.state_struct.embed_norm_w_va,
            .out_hidden_va = ws.hidden_s.va,
            .m_tokens = cur_m_u32,
            .hidden_size = H,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(queues[r], kernels[r].embed_norm, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null);
        if (vis_count > 0) {
            const inj_k = kernels[r].vis_inject orelse return error.KernelNotLoaded;
            const inj_args = abi.Hix2VitInjectArgs{
                .vis_pos_va = vis_pos_vas.?[r],
                .text_emb_va = ws.hidden_s.va,
                .vis_emb_va = vis_embeds_vas.?[r],
                .num_vis_tokens = vis_count,
                .hidden_dim = H,
                .seq_len = cur_m_u32,
                .dst_is_f32 = 1,
            };
            try m.device.submitKernel(queues[r], inj_k, .{ vis_count, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null);
        }
    }

    for (0..PagerMod.NUM_VISITS) |v| {
        for (0..w) |r| {
            try submitVisitPreD1(models[r], workspaces[r], queues[r], kernels[r], kv_mode, seq_idx, v, pos_u32, cur_m, capture_last, (r == 0) and want_last_taps, (r == 0) and verify_all_taps, &lst[r]);
        }
        if (w > 1) {
            try tp_group.allReduceF16(o_out_vas[0..w], o_out_vas[0..w], cur_m * H, queues[0..w], sigs[0..w]);
        }
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            try submitVisitD2ToE(m, ws, queues[r], k, seq_idx, v, pos_u32, cur_m, &lst[r]);
            const mws_k = k.moe_weighted_sum_f32 orelse return error.KernelNotLoaded;
            const mw = MoeWeightedSumF16Args{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .out_f16_va = ws.post_attn_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .top_k = top_k,
            };
            try m.device.submitKernel(queues[r], mws_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null);
        }
        if (w > 1) {
            try tp_group.allReduceF32(post_attn_vas[0..w], post_attn_vas[0..w], cur_m * H, queues[0..w], sigs[0..w]);
        }
        const ve = PagerMod.VISIT_TABLE[v];
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const vis = adjustedVisitDesc(m, v, seq_idx, @as(usize, m.num_kv_heads) * cfg.head_dim);
            const bs_stride: u32 = @intCast(ws.max_chunk * H);
            const scr_k = k.sconv_residual_f32 orelse return error.KernelNotLoaded;
            const scr = abi.Hix2PrefillSconvResArgs{
                .o_out_va = ws.post_attn_s.va,
                .attn_state_va = vis.mlp_state_va,
                .conv_w_va = lay.post_mlp_conv_w_va,
                .post_attn_va = 0,
                .hidden_va = ws.residual_s.va,
                .residual_va = ws.hidden_s.va,
                .block_states_va = ws.block_states_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .seq_pos_start = pos_u32,
                .is_boundary = 0,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
            };
            try m.device.submitKernel(queues[r], scr_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null);

            const scom_k = k.sconv_state_commit_f32 orelse return error.KernelNotLoaded;
            const scom = SconvCommitArgs{
                .src_f16_va = ws.post_attn_s.va,
                .state_f32_va = vis.mlp_state_va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
            };
            const wait_this_visit = (!capture_last and !verify_all_logits) and (v + 1 == PagerMod.NUM_VISITS);
            try m.device.submitKernel(queues[r], scom_k, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scom), if (wait_this_visit) &sigs[r] else null);
        }
    }

    if (verify_all_logits) {
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const bs_stride: u32 = @intCast(ws.max_chunk * H);
            const v_loc: u32 = m.vocab_local;

            const far = abi.Hix2PrefillAttnResArgs{
                .block_states_va = ws.block_states_s.va,
                .partial_va = ws.hidden_s.va,
                .query_va = m.final_ar_q_va,
                .norm_w_va = 0,
                .out_f32_va = ws.ar_qkv_s.va,
                .out_f16_va = 0,
                .m_tokens = cur_m_u32,
                .n_blocks = lst[r].n_blocks,
                .num_queries = 1,
                .hidden_size = H,
                .block_stride_elems = bs_stride,
                .tok_stride_elems = H,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], k.attn_res, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null);

            for (0..cur_m) |ti| {
                const tap_va = if (r == 0 and verify_all_taps) (ws.verify_taps_s.va + (@as(u64, ti) * NUM_TAPS + 3) * H * @sizeOf(u16)) else 0;
                const fn_args = abi.Hix2PrefillFinalNormArgs{
                    .in_f32_va = ws.ar_qkv_s.va + @as(u64, ti) * H * @sizeOf(f32),
                    .norm_w_va = m.final_norm_w_va,
                    .out_f16_va = ws.hq_s.va + @as(u64, ti) * H * @sizeOf(u16),
                    .tap_bf16_va = tap_va,
                    .hidden_size = H,
                    .write_tap = if (r == 0 and verify_all_taps) 1 else 0,
                    .rms_eps = cfg.rms_norm_eps,
                    .pad = 0,
                };
                try m.device.submitKernel(queues[r], k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);
            }

            const lm_seg = [_]abi.Hix2DenseGemmSeg{
                .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .out_va = ws.verify_logits_s.va, .g_begin = 0, .g_end = 0, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
            };
            try submitDenseGemm(m.device, queues[r], k, cur_m_u32, H, &lm_seg, true);

            const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
            for (0..cur_m) |ti| {
                const sav = SoftcapArgmaxValArgs{
                    .logits_va = ws.verify_logits_s.va + @as(u64, ti) * v_loc * @sizeOf(f32),
                    .out_val_va = ws.argmax_val_s.va + @as(u64, ti) * @sizeOf(f32),
                    .out_idx_va = (if (w == 1) ws.verify_out_toks_s.va else ws.argmax_idx_s.va) + @as(u64, ti) * @sizeOf(u32),
                    .vocab_size = v_loc,
                    .softcap = SOFTCAP,
                };
                try m.device.submitKernel(queues[r], sav_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), if (w == 1 and ti + 1 == cur_m) &sigs[r] else null);
            }
        }
        if (w > 1) {
            try tp_group.argmaxF32(val_vas[0..w], idx_vas[0..w], verify_out_tok_vas[0..w], vocab_offsets[0..w], cur_m, queues[0..w], sigs[0..w]);
        } else {
            try models[0].device.waitSignal(queues[0], &sigs[0], 60_000_000_000);
        }
    } else if (capture_last) {
        const last_off = @as(u64, cur_m - 1) * H * @sizeOf(f32);
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const bs_stride: u32 = @intCast(ws.max_chunk * H);
            const v_loc: u32 = m.vocab_local;

            const far = abi.Hix2PrefillAttnResArgs{
                .block_states_va = ws.block_states_s.va + last_off,
                .partial_va = ws.hidden_s.va + last_off,
                .query_va = m.final_ar_q_va,
                .norm_w_va = 0,
                .out_f32_va = m.state_struct.ar_qkv_va,
                .out_f16_va = 0,
                .m_tokens = 1,
                .n_blocks = lst[r].n_blocks,
                .num_queries = 1,
                .hidden_size = H,
                .block_stride_elems = bs_stride,
                .tok_stride_elems = 0,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null);

            const fn_args = abi.Hix2PrefillFinalNormArgs{
                .in_f32_va = m.state_struct.ar_qkv_va,
                .norm_w_va = m.final_norm_w_va,
                .out_f16_va = m.state_struct.hq_va,
                .tap_bf16_va = if (r == 0 and want_last_taps) (m.taps_bf16_slice.va + 3 * H * @sizeOf(u16)) else 0,
                .hidden_size = H,
                .write_tap = if (r == 0 and want_last_taps) 1 else 0,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);

            const lm = abi.Hix2DenseGemvArgs{
                .x_va = m.state_struct.hq_va,
                .w_va = m.lm_head_w_va,
                .out_f16_va = 0,
                .out_f32_va = m.out_logits_slice.va,
                .m_tokens = 1,
                .n_rows = v_loc,
                .k_cols = H,
                .use_slc = 1,
            };
            try m.device.submitKernel(queues[r], k.dense_gemv, .{ (v_loc + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&lm), null);

            const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
            const sav = SoftcapArgmaxValArgs{
                .logits_va = m.out_logits_slice.va,
                .out_val_va = ws.argmax_val_s.va,
                .out_idx_va = if (w == 1) ws.out_tok_s.va else ws.argmax_idx_s.va,
                .vocab_size = v_loc,
                .softcap = SOFTCAP,
            };
            try m.device.submitKernel(queues[r], sav_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), if (w == 1) &sigs[r] else null);
        }
        if (w > 1) {
            try tp_group.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], 1, queues[0..w], sigs[0..w]);
        } else {
            try models[0].device.waitSignal(queues[0], &sigs[0], 60_000_000_000);
        }
    } else {
        for (0..w) |r| {
            try models[r].device.waitSignal(queues[r], &sigs[r], 60_000_000_000);
        }
    }
}

pub fn runPrefillChunkTpEx(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    tokens: []const u32,
    pos: usize,
    capture_last: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
) !void {
    return runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        0,
        tokens,
        pos,
        capture_last,
        false,
        false,
        false,
        vis_embeds_vas,
        vis_pos_vas,
        vis_count,
    );
}

pub fn runPrefillChunkTp(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    tokens: []const u32,
    pos: usize,
    capture_last: bool,
) !void {
    return runPrefillChunkTpEx(models, workspaces, queues, sigs, kernels, tp_group, kv_mode, tokens, pos, capture_last, null, null, 0);
}

pub fn runPrefillSeqRange48VisitTpEx(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    capture_last: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
    out_taps_bf16: ?[]u16,
    out_token: ?*u32,
) !void {
    const w: usize = @intCast(tp_group.world);
    if (tokens.len == 0 or tokens.len > workspaces[0].max_chunk) return error.InvalidArgs;
    for (0..w) |r| {
        try models[r].syncBlockTableForSeqRange(seq_idx, start_pos, tokens.len + 2);
    }
    try runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tokens,
        start_pos,
        capture_last,
        out_taps_bf16 != null,
        false,
        false,
        vis_embeds_vas,
        vis_pos_vas,
        vis_count,
    );
    if (out_taps_bf16) |ot| {
        try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), models[0].arena.buf, models[0].taps_bf16_slice.offset);
    }
    if (out_token) |otok| {
        var tok_arr: [1]u32 = undefined;
        try workspaces[0].arena.copyOut(models[0].device, std.mem.sliceAsBytes(&tok_arr), workspaces[0].out_tok_s);
        otok.* = tok_arr[0];
    }
}

pub fn runVerifySeqRange48VisitTp(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_tokens: []u32,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    const w: usize = @intCast(tp_group.world);
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > workspaces[0].max_chunk) return error.InvalidArgs;
    if (out_tokens.len != tokens.len) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }
    for (0..w) |r| {
        try models[r].syncBlockTableForSeqRange(seq_idx, start_pos, tokens.len + 2);
    }
    try runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tokens,
        start_pos,
        false,
        false,
        true,
        out_all_taps_bf16 != null,
        null,
        null,
        0,
    );
    try models[0].device.copyD2H(std.mem.sliceAsBytes(out_tokens), workspaces[0].arena.buf, workspaces[0].verify_out_toks_s.offset);
    if (out_all_taps_bf16) |ot| {
        try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), workspaces[0].arena.buf, workspaces[0].verify_taps_s.offset);
    }
}

pub fn runVerifyRange48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > ws.max_chunk) return error.InvalidArgs;
    if (out_all_logits.len != tokens.len * @as(usize, m.vocab_size)) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }

    try m.syncBlockTableForRange(0, start_pos + tokens.len + 2);
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));

    try runPrefillChunkCore(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        ws.tokens_s.va,
        start_pos,
        tokens.len,
        false,
        false,
        true,
        out_all_taps_bf16 != null,
    );

    try m.device.copyD2H(
        std.mem.sliceAsBytes(out_all_logits),
        ws.arena.buf,
        ws.verify_logits_s.offset,
    );
    if (out_all_taps_bf16) |ot| {
        try m.device.copyD2H(
            std.mem.sliceAsBytes(ot),
            ws.arena.buf,
            ws.verify_taps_s.offset,
        );
    }
}

pub fn runVerifySeqRange48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    sampling: SamplingParams,
    out_tokens: []u32,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > ws.max_chunk) return error.InvalidArgs;
    if (out_tokens.len != tokens.len) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }
    try m.pager.ensureRangeAllVisits(seq_idx, start_pos, tokens.len + 2);
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));

    try runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        seq_idx,
        ws.tokens_s.va,
        start_pos,
        tokens.len,
        false,
        false,
        true,
        out_all_taps_bf16 != null,
        0,
        0,
        0,
        sampling,
        start_pos,
    );

    try m.device.copyD2H(
        std.mem.sliceAsBytes(out_tokens),
        ws.arena.buf,
        ws.verify_out_toks_s.offset,
    );
    if (out_all_taps_bf16) |ot| {
        try m.device.copyD2H(
            std.mem.sliceAsBytes(ot),
            ws.arena.buf,
            ws.verify_taps_s.offset,
        );
    }
}

pub fn runVerifySeqRange48VisitLogits(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > ws.max_chunk) return error.InvalidArgs;
    if (out_all_logits.len != tokens.len * @as(usize, m.vocab_size)) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }
    try m.pager.ensureRangeAllVisits(seq_idx, start_pos, tokens.len + 2);
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));

    try runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        seq_idx,
        ws.tokens_s.va,
        start_pos,
        tokens.len,
        false,
        false,
        true,
        out_all_taps_bf16 != null,
        0,
        0,
        0,
        .{},
        start_pos,
    );

    try m.device.copyD2H(
        std.mem.sliceAsBytes(out_all_logits),
        ws.arena.buf,
        ws.verify_logits_s.offset,
    );
    if (out_all_taps_bf16) |ot| {
        try m.device.copyD2H(
            std.mem.sliceAsBytes(ot),
            ws.arena.buf,
            ws.verify_taps_s.offset,
        );
    }
}

pub fn runVerifySeqRange48VisitTpLogits(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    const w: usize = @intCast(tp_group.world);
    const v_tot: usize = models[0].vocab_size;
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > workspaces[0].max_chunk) return error.InvalidArgs;
    if (out_all_logits.len != tokens.len * v_tot) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }
    for (0..w) |r| {
        try models[r].syncBlockTableForSeqRange(seq_idx, start_pos, tokens.len + 2);
    }
    try runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tokens,
        start_pos,
        false,
        false,
        true,
        out_all_taps_bf16 != null,
        null,
        null,
        0,
    );
    var max_v_loc: usize = 0;
    for (0..w) |r| max_v_loc = @max(max_v_loc, models[r].vocab_local);
    const shard = try models[0].allocator.alloc(f32, tokens.len * max_v_loc);
    defer models[0].allocator.free(shard);
    for (0..w) |r| {
        const mr = models[r];
        const ws = workspaces[r];
        const v_loc: usize = mr.vocab_local;
        const dst_s = shard[0 .. tokens.len * v_loc];
        try mr.device.copyD2H(std.mem.sliceAsBytes(dst_s), ws.arena.buf, ws.verify_logits_s.offset);
        for (0..tokens.len) |ti| {
            @memcpy(
                out_all_logits[ti * v_tot + mr.vocab_start ..][0..v_loc],
                dst_s[ti * v_loc ..][0..v_loc],
            );
        }
    }
    if (out_all_taps_bf16) |ot| {
        try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), workspaces[0].arena.buf, workspaces[0].verify_taps_s.offset);
    }
}

pub fn runPrefill48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    prompt_tokens: []const u32,
    chunk_size: usize,
    out_logits: ?[]f32,
    out_taps_bf16: ?[]u16,
    out_token: ?*u32,
) !void {
    const a = m.allocator;
    try m.resetForKvMode(kv_mode);
    try m.syncBlockTableForRange(0, prompt_tokens.len + 4);
    if (prompt_tokens.len > 1_048_576) return error.OutOfMemory;
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(prompt_tokens));

    var pos: usize = 0;
    var chunk_idx: usize = 0;
    while (pos < prompt_tokens.len) : (chunk_idx += 1) {
        const cur_m: usize = @min(chunk_size, prompt_tokens.len - pos);
        const is_last_chunk = (pos + cur_m == prompt_tokens.len);

        try runPrefillChunkCore(
            m,
            ws,
            q,
            sig,
            k,
            kv_mode,
            ws.tokens_s.va + @as(u64, pos) * @sizeOf(u32),
            pos,
            cur_m,
            is_last_chunk,
            out_taps_bf16 != null,
            false,
            false,
        );

        if (!is_last_chunk and (chunk_idx + 1) % 16 == 0) {
            try m.device.submitBarrier(q, &.{}, sig);
            try m.device.waitSignal(q, sig, 60_000_000_000);
        }

        pos += cur_m;
    }

    if (out_logits) |olg| {
        try m.device.copyD2H(std.mem.sliceAsBytes(olg), m.arena.buf, m.out_logits_slice.offset);
    }
    if (out_taps_bf16) |ot| {
        try m.device.copyD2H(std.mem.sliceAsBytes(ot), m.arena.buf, m.taps_bf16_slice.offset);
    }
    if (out_token) |otok| {
        var tok_arr: [1]u32 = undefined;
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(&tok_arr), ws.out_tok_s);
        otok.* = tok_arr[0];
    }
    _ = a;
}

/// Captures a single sequence's 48-visit ShortConv states + SWA KV ring blocks
/// so a subsequent sequence hitting a RadixTree prefix can restore exact SWA+conv state
/// without recomputing `[0 .. prefix_len)`.
pub const SeqPrefixSnapshot = struct {
    prefix_tokens: usize,
    k_states: [PagerMod.NUM_VISITS][]u8,
    v_states: [PagerMod.NUM_VISITS][]u8,
    attn_states: [PagerMod.NUM_VISITS][]u8,
    mlp_states: [PagerMod.NUM_VISITS][]u8,
    swa_blocks: [PagerMod.NUM_VISITS][]u8,
    swa_num_blocks: usize,

    pub fn init(allocator: std.mem.Allocator, m: *const decode.MegaModel, prefix_tokens: usize) !SeqPrefixSnapshot {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const swa_blks = @min((prefix_tokens + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE, cfg.sliding_window_size / PagerMod.BLOCK_SIZE);

        var snap = SeqPrefixSnapshot{
            .prefix_tokens = prefix_tokens,
            .k_states = undefined,
            .v_states = undefined,
            .attn_states = undefined,
            .mlp_states = undefined,
            .swa_blocks = undefined,
            .swa_num_blocks = swa_blks,
        };
        var inited: usize = 0;
        errdefer {
            for (0..inited) |v| {
                allocator.free(snap.k_states[v]);
                allocator.free(snap.v_states[v]);
                allocator.free(snap.attn_states[v]);
                allocator.free(snap.mlp_states[v]);
                allocator.free(snap.swa_blocks[v]);
            }
        }
        for (0..PagerMod.NUM_VISITS) |v| {
            snap.k_states[v] = try allocator.alloc(u8, k_bytes);
            snap.v_states[v] = try allocator.alloc(u8, k_bytes);
            snap.attn_states[v] = try allocator.alloc(u8, h_bytes);
            snap.mlp_states[v] = try allocator.alloc(u8, h_bytes);
            const swa_bytes = if (PagerMod.VISIT_TABLE[v].is_sliding) swa_blks * m.pager.block_bytes else 0;
            snap.swa_blocks[v] = try allocator.alloc(u8, swa_bytes);
            inited = v + 1;
        }
        return snap;
    }

    pub fn deinit(self: *SeqPrefixSnapshot, allocator: std.mem.Allocator) void {
        for (0..PagerMod.NUM_VISITS) |v| {
            allocator.free(self.k_states[v]);
            allocator.free(self.v_states[v]);
            allocator.free(self.attn_states[v]);
            allocator.free(self.mlp_states[v]);
            allocator.free(self.swa_blocks[v]);
        }
    }

    pub fn saveFromSeq(self: *SeqPrefixSnapshot, m: *const decode.MegaModel, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const blk_bytes = m.pager.block_bytes;

        for (0..PagerMod.NUM_VISITS) |v| {
            try m.device.copyD2H(self.k_states[v], m.arena.buf, m.pager.k_state_slices[v].offset + seq_idx * k_bytes);
            try m.device.copyD2H(self.v_states[v], m.arena.buf, m.pager.v_state_slices[v].offset + seq_idx * k_bytes);
            try m.device.copyD2H(self.attn_states[v], m.arena.buf, m.pager.attn_state_slices[v].offset + seq_idx * h_bytes);
            try m.device.copyD2H(self.mlp_states[v], m.arena.buf, m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes);
            if (PagerMod.VISIT_TABLE[v].is_sliding and self.swa_num_blocks > 0) {
                const max_l = m.pager.maxLogicalBlocksForVisit(v);
                for (0..self.swa_num_blocks) |lb| {
                    const phys = m.pager.host_tables[v][seq_idx * max_l + lb];
                    if (phys == PagerMod.TAP_NONE) continue;
                    try m.device.copyD2H(self.swa_blocks[v][lb * blk_bytes ..][0..blk_bytes], m.arena.buf, m.pager.kv_pool_slices[v].offset + @as(usize, phys) * blk_bytes);
                }
            }
        }
    }

    pub fn restoreToSeq(self: *const SeqPrefixSnapshot, m: *decode.MegaModel, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const blk_bytes = m.pager.block_bytes;

        if (self.prefix_tokens > 0) {
            for (0..PagerMod.NUM_VISITS) |v| {
                if (PagerMod.VISIT_TABLE[v].is_sliding) {
                    const n_t = @min(self.prefix_tokens, cfg.sliding_window_size);
                    for (0..n_t) |p| _ = try m.pager.ensureSlot(seq_idx, v, p);
                }
            }
            try m.pager.syncTablesToDevice(m.device, &m.arena);
        }

        for (0..PagerMod.NUM_VISITS) |v| {
            try m.device.copyH2D(m.arena.buf, m.pager.k_state_slices[v].offset + seq_idx * k_bytes, self.k_states[v]);
            try m.device.copyH2D(m.arena.buf, m.pager.v_state_slices[v].offset + seq_idx * k_bytes, self.v_states[v]);
            try m.device.copyH2D(m.arena.buf, m.pager.attn_state_slices[v].offset + seq_idx * h_bytes, self.attn_states[v]);
            try m.device.copyH2D(m.arena.buf, m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes, self.mlp_states[v]);
            if (PagerMod.VISIT_TABLE[v].is_sliding and self.swa_num_blocks > 0) {
                const max_l = m.pager.maxLogicalBlocksForVisit(v);
                for (0..self.swa_num_blocks) |lb| {
                    const phys = m.pager.host_tables[v][seq_idx * max_l + lb];
                    if (phys == PagerMod.TAP_NONE) continue;
                    try m.device.copyH2D(m.arena.buf, m.pager.kv_pool_slices[v].offset + @as(usize, phys) * blk_bytes, self.swa_blocks[v][lb * blk_bytes ..][0..blk_bytes]);
                }
            }
        }
    }
};

/// Zero-PCIe GPU-only snapshot of 48-visit ShortConv states + SWA KV ring blocks
/// copied directly in VRAM via `hix2_copy_bytes_u32`. Supports arbitrary `prefix_tokens > 1024`.
pub const VramSeqSnapshot = struct {
    prefix_tokens: usize,
    buf: hal.GpuBuf,
    k_off: [PagerMod.NUM_VISITS]usize,
    v_off: [PagerMod.NUM_VISITS]usize,
    attn_off: [PagerMod.NUM_VISITS]usize,
    mlp_off: [PagerMod.NUM_VISITS]usize,
    swa_off: [PagerMod.NUM_VISITS]usize,
    saved_swa_mask: [PagerMod.NUM_VISITS]u64 = @splat(0),
    k_bytes: usize,
    h_bytes: usize,
    blk_bytes: usize,
    swa_num_blocks: usize,

    pub fn init(device: hal.DeviceHAL, m: *const decode.MegaModel, prefix_tokens: usize) !VramSeqSnapshot {
        comptime {
            std.debug.assert(cfg.sliding_window_size / PagerMod.BLOCK_SIZE <= 64);
        }
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const blk_bytes = m.pager.block_bytes;
        const swa_blks = @min((prefix_tokens + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE, cfg.sliding_window_size / PagerMod.BLOCK_SIZE);

        var snap = VramSeqSnapshot{
            .prefix_tokens = prefix_tokens,
            .buf = undefined,
            .k_off = undefined,
            .v_off = undefined,
            .attn_off = undefined,
            .mlp_off = undefined,
            .swa_off = undefined,
            .saved_swa_mask = @splat(0),
            .k_bytes = k_bytes,
            .h_bytes = h_bytes,
            .blk_bytes = blk_bytes,
            .swa_num_blocks = swa_blks,
        };
        var cursor: usize = 0;
        for (0..PagerMod.NUM_VISITS) |v| {
            snap.k_off[v] = cursor;
            cursor += k_bytes;
            snap.v_off[v] = cursor;
            cursor += k_bytes;
            snap.attn_off[v] = cursor;
            cursor += h_bytes;
            snap.mlp_off[v] = cursor;
            cursor += h_bytes;
            snap.swa_off[v] = cursor;
            if (PagerMod.VISIT_TABLE[v].is_sliding) {
                cursor += swa_blks * blk_bytes;
            }
        }
        snap.buf = try device.allocMem(m.dev_idx, std.mem.alignForward(usize, cursor, 4096), m.arena.buf.kind);
        return snap;
    }

    pub fn deinit(self: *VramSeqSnapshot, device: hal.DeviceHAL) void {
        device.freeMem(self.buf);
    }

    fn submitCopy(dev: hal.DeviceHAL, qh: hal.QueueHandle, ck: hal.KernelDesc, src_va: u64, dst_va: u64, bytes: usize, end_sig: ?*hal.Signal) !void {
        const n_u32: u32 = @intCast(bytes / 4);
        const blocks: u32 = @max(@as(u32, 1), (n_u32 + 255) / 256);
        const args = abi.Hix2CopyBytesU32Args{ .src_va = src_va, .dst_va = dst_va, .count_u32 = n_u32, .pad = 0 };
        try dev.submitKernel(qh, ck, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), end_sig);
    }

    fn transferSeq(
        self: anytype,
        m: *const decode.MegaModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        copy_k: hal.KernelDesc,
        seq_idx: usize,
        comptime is_save: bool,
    ) !void {
        for (0..PagerMod.NUM_VISITS) |v| {
            const is_last_v = (v + 1 == PagerMod.NUM_VISITS);
            const has_swa = PagerMod.VISIT_TABLE[v].is_sliding and self.swa_num_blocks > 0;
            var mask: u64 = 0;
            if (has_swa and (is_save or self.saved_swa_mask[v] != 0)) {
                const max_l = m.pager.maxLogicalBlocksForVisit(v);
                for (0..self.swa_num_blocks) |lb| {
                    const bit = @as(u64, 1) << @as(u6, @intCast(lb));
                    if (!is_save and (self.saved_swa_mask[v] & bit) == 0) continue;
                    const phys = m.pager.host_tables[v][seq_idx * max_l + lb];
                    if (phys == PagerMod.TAP_NONE) continue;
                    if (is_save) mask |= bit;
                    const kv_va = m.pager.kv_pool_slices[v].va + @as(u64, phys) * self.blk_bytes;
                    const snap_va = self.buf.va + self.swa_off[v] + lb * self.blk_bytes;
                    try submitCopy(m.device, q, copy_k, if (is_save) kv_va else snap_va, if (is_save) snap_va else kv_va, self.blk_bytes, null);
                }
            }
            if (is_save) self.saved_swa_mask[v] = mask;
            const pairs = [_][2]u64{
                .{ m.pager.kStateVaForSeq(v, seq_idx), self.buf.va + self.k_off[v] },
                .{ m.pager.vStateVaForSeq(v, seq_idx), self.buf.va + self.v_off[v] },
                .{ m.pager.attnStateVaForSeq(v, seq_idx), self.buf.va + self.attn_off[v] },
                .{ m.pager.mlpStateVaForSeq(v, seq_idx), self.buf.va + self.mlp_off[v] },
            };
            const sizes = [_]usize{ self.k_bytes, self.k_bytes, self.h_bytes, self.h_bytes };
            inline for (0..4) |pi| {
                const esig: ?*hal.Signal = if (is_last_v and pi == 3) sig else null;
                try submitCopy(m.device, q, copy_k, pairs[pi][if (is_save) 0 else 1], pairs[pi][if (is_save) 1 else 0], sizes[pi], esig);
            }
        }
        try m.device.waitSignal(q, sig, 60_000_000_000);
    }

    pub fn saveFromSeq(self: *VramSeqSnapshot, m: *const decode.MegaModel, q: hal.QueueHandle, sig: *hal.Signal, copy_k: hal.KernelDesc, seq_idx: usize) !void {
        return self.transferSeq(m, q, sig, copy_k, seq_idx, true);
    }

    pub fn restoreToSeq(self: *const VramSeqSnapshot, m: *decode.MegaModel, q: hal.QueueHandle, sig: *hal.Signal, copy_k: hal.KernelDesc, seq_idx: usize) !void {
        var ensured_any = false;
        for (0..PagerMod.NUM_VISITS) |v| {
            if (PagerMod.VISIT_TABLE[v].is_sliding and self.saved_swa_mask[v] != 0) {
                for (0..self.swa_num_blocks) |lb| {
                    if ((self.saved_swa_mask[v] & (@as(u64, 1) << @as(u6, @intCast(lb)))) != 0) {
                        _ = try m.pager.ensureSlot(seq_idx, v, lb * PagerMod.BLOCK_SIZE);
                        ensured_any = true;
                    }
                }
            }
        }
        if (ensured_any) {
            try m.pager.syncTablesToDevice(m.device, &m.arena);
        }
        return self.transferSeq(m, q, sig, copy_k, seq_idx, false);
    }
};

/// Prefills `tokens` starting at `start_pos` for an arbitrary `seq_idx` in `MegaModel`
/// without resetting other sequences in the multi-seq pool.
pub fn runPrefillSeqRange48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    capture_last: bool,
    out_logits: ?[]f32,
    out_token: ?*u32,
) !void {
    return runPrefillSeqRange48VisitEx(m, ws, q, sig, k, kv_mode, seq_idx, start_pos, tokens, capture_last, null, null, .{}, out_logits, null, out_token);
}

pub fn runPrefillSeqRange48VisitEx(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    capture_last: bool,
    vis_embeds_va: ?u64,
    vis_positions: ?[]const u32,
    sampling: SamplingParams,
    out_logits: ?[]f32,
    out_taps_bf16: ?[]u16,
    out_token: ?*u32,
) !void {
    if (tokens.len == 0 or tokens.len > ws.max_chunk) return error.InvalidArgs;
    try m.pager.ensureRangeAllVisits(seq_idx, start_pos, tokens.len + 2);
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));

    var vis_va: u64 = 0;
    var vis_pos_va: u64 = 0;
    var vis_cnt: u32 = 0;
    if (vis_positions) |vp| {
        if (vp.len > 0) {
            vis_va = vis_embeds_va orelse return error.InvalidArgs;
            if (vp.len > ws.max_chunk) return error.InvalidArgs;
            try m.device.copyH2D(ws.arena.buf, ws.vis_pos_s.offset, std.mem.sliceAsBytes(vp));
            vis_pos_va = ws.vis_pos_s.va;
            vis_cnt = @intCast(vp.len);
        }
    }

    try runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        seq_idx,
        ws.tokens_s.va,
        start_pos,
        tokens.len,
        capture_last,
        out_taps_bf16 != null,
        false,
        false,
        vis_va,
        vis_pos_va,
        vis_cnt,
        sampling,
        start_pos + tokens.len,
    );

    if (out_logits) |olg| {
        try m.device.copyD2H(std.mem.sliceAsBytes(olg), m.arena.buf, m.out_logits_slice.offset);
    }
    if (out_taps_bf16) |ot| {
        try m.device.copyD2H(std.mem.sliceAsBytes(ot), m.arena.buf, m.taps_bf16_slice.offset);
    }
    if (out_token) |otok| {
        var tok_arr: [1]u32 = undefined;
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(&tok_arr), ws.out_tok_s);
        otok.* = tok_arr[0];
    }
}

pub const RaggedDecodeKernels = struct {
    kv_prep_paged: hal.KernelDesc,
    rel_attn_split: hal.KernelDesc,
    rel_attn_reduce: hal.KernelDesc,
    sconv_res: hal.KernelDesc,
    sconv_res_f32: hal.KernelDesc,
    moe_group: hal.KernelDesc,
    moe_fwht_scale: hal.KernelDesc,
    hi2_moe: hal.KernelDesc,
};

pub const RaggedDecodeScratch = struct {
    buf: hal.GpuBuf,
    max_batch: usize,
    max_splits: u32,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
    seq_pos_va: u64,
    seq_pos_off: usize,
    seq_ids_va: u64,
    seq_ids_off: usize,
    split_m_va: u64,
    split_l_va: u64,
    split_o_va: u64,
    active_experts_va: u64,
    expert_offsets_va: u64,
    expert_pairs_va: u64,
    num_active_va: u64,
    x_rot_va: u64,
    gu_va: u64,
    hq_va: u64,
    logits_va: u64,
    logits_off: usize,
    argmax_val_va: u64,
    argmax_idx_va: u64,
    out_tok_va: u64,
    out_tok_off: usize,
};

/// Fuses D decode tokens (rows `[0..D)`) and one P-token prefill chunk (rows `[D..D+P)`)
/// across all 48 visits on TP >= 1 so Stage A/B, D1 o_proj, D3+D4+E MoE, TP AllReduces,
/// and LM head run once per step in unified weight-load passes.
pub fn runRaggedStep48VisitTp(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    scratches: []const RaggedDecodeScratch,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    r_kernels: []const RaggedDecodeKernels,
    tp_group: ?*p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    dec_tokens: []const u32,
    dec_pos: []const u32,
    dec_seq_ids: []const u32,
    dec_sampling: []const SamplingParams,
    pref_seq_idx: usize,
    pref_pos: usize,
    pref_tokens: []const u32,
    pref_capture_last: bool,
    pref_vis_embeds_vas: ?[]const u64,
    pref_vis_pos_vas: ?[]const u64,
    pref_vis_count: u32,
    pref_sampling: SamplingParams,
    out_dec_tokens: []u32,
    out_pref_token: ?*u32,
    out_pref_taps_bf16: ?[]u16,
    out_lm_logits: ?[]f32,
) !void {
    const w: usize = if (tp_group) |tg| @intCast(tg.world) else 1;
    if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
    if (models.len < w or workspaces.len < w or scratches.len < w or queues.len < w or sigs.len < w or kernels.len < w or r_kernels.len < w) return error.InvalidArgs;

    const D_len = dec_tokens.len;
    const P_len = pref_tokens.len;
    const M_tot = D_len + P_len;
    if (D_len == 0 or P_len == 0 or D_len > scratches[0].max_batch or M_tot > workspaces[0].max_chunk) return error.InvalidArgs;
    if (dec_pos.len != D_len or dec_seq_ids.len != D_len or dec_sampling.len != D_len or out_dec_tokens.len != D_len) return error.InvalidArgs;
    if (pref_vis_count > 0 and (pref_vis_embeds_vas == null or pref_vis_pos_vas == null)) return error.InvalidArgs;

    const H = cfg.hidden_size;
    const nh = models[0].num_heads;
    const nkv = models[0].num_kv_heads;
    const hd = cfg.head_dim;
    const q_ch = nh * hd;
    const kv_ch = nkv * hd;
    const top_k = cfg.num_experts_per_tok;
    const D_u32: u32 = @intCast(D_len);
    const P_u32: u32 = @intCast(P_len);
    const M_u32: u32 = @intCast(M_tot);
    const pref_pos_u32: u32 = @intCast(pref_pos);
    const lm_m: usize = D_len + @as(usize, if (pref_capture_last) 1 else 0);
    const lm_m_u32: u32 = @intCast(lm_m);
    const h_grid: u32 = (H + 255) / 256;
    const p32_grid: u32 = (P_u32 + 31) / 32;
    const m32_grid: u32 = (M_u32 + 31) / 32;

    var o_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var post_attn_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var vocab_offsets: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
    var lst: [abi.HIX2_TP_MAX_WORLD]PrefillLoopState = @splat(PrefillLoopState{});

    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        const rs = scratches[r];
        try m.pager.ensureRangeAllVisits(pref_seq_idx, pref_pos, P_len + 2);
        for (0..D_len) |di| {
            try m.pager.ensureRangeAllVisits(dec_seq_ids[di], dec_pos[di], 2);
        }
        try m.pager.syncTablesToDevice(m.device, &m.arena);

        try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(dec_tokens));
        try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset + D_len * @sizeOf(u32), std.mem.sliceAsBytes(pref_tokens));
        try m.device.copyH2D(rs.buf, rs.seq_pos_off, std.mem.sliceAsBytes(dec_pos));
        try m.device.copyH2D(rs.buf, rs.seq_ids_off, std.mem.sliceAsBytes(dec_seq_ids));

        o_out_vas[r] = ws.o_out_s.va;
        post_attn_vas[r] = ws.post_attn_s.va;
        val_vas[r] = rs.argmax_val_va;
        idx_vas[r] = rs.argmax_idx_va;
        out_tok_vas[r] = rs.out_tok_va;
        vocab_offsets[r] = m.vocab_start;

        const emb_args = abi.Hix2PrefillEmbedArgs{
            .tokens_va = ws.tokens_s.va,
            .embed_table_va = m.embed_table_va,
            .embed_norm_w_va = m.state_struct.embed_norm_w_va,
            .out_hidden_va = ws.hidden_s.va,
            .m_tokens = M_u32,
            .hidden_size = H,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(queues[r], kernels[r].embed_norm, .{ M_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null);
        if (pref_vis_count > 0) {
            const inj_k = kernels[r].vis_inject orelse return error.KernelNotLoaded;
            const inj_args = abi.Hix2VitInjectArgs{
                .vis_pos_va = pref_vis_pos_vas.?[r],
                .text_emb_va = ws.hidden_s.va + @as(u64, D_len) * H * @sizeOf(f32),
                .vis_emb_va = pref_vis_embeds_vas.?[r],
                .num_vis_tokens = pref_vis_count,
                .hidden_dim = H,
                .seq_len = P_u32,
                .dst_is_f32 = 1,
            };
            try m.device.submitKernel(queues[r], inj_k, .{ pref_vis_count, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null);
        }
    }

    const pref_q_off_u16: u64 = @as(u64, D_len) * q_ch * @sizeOf(u16);
    const pref_kv_off_u16: u64 = @as(u64, D_len) * kv_ch * @sizeOf(u16);
    const pref_rel_off_u16: u64 = @as(u64, D_len) * nh * cfg.d_rel * @sizeOf(u16);
    const pref_sink_off_f32: u64 = @as(u64, D_len) * nh * @sizeOf(f32);
    const pref_dyn_off_f32: u64 = @as(u64, D_len) * nkv * 4 * @sizeOf(f32);
    const pref_h_off_u16: u64 = @as(u64, D_len) * H * @sizeOf(u16);
    const pref_h_off_f32: u64 = @as(u64, D_len) * H * @sizeOf(f32);

    const want_pref_taps = (out_pref_taps_bf16 != null) and pref_capture_last;
    for (0..PagerMod.NUM_VISITS) |v| {
        const ve = PagerMod.VISIT_TABLE[v];
        const l3_cfg = computePrefillL3Splits(pref_pos_u32, P_u32, ve.window, nkv, models[0].mega_ctas);
        const q_tiles: u32 = (P_u32 + 15) / 16;

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const rs = scratches[r];
            const k = kernels[r];
            const rk = r_kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const pvis = adjustedVisitDesc(m, v, pref_seq_idx, kv_ch);
            const max_l_blocks: u32 = @intCast(m.pager.maxLogicalBlocksForVisit(v));

            // Shared Stage A + Stage B across all D + P tokens
            try submitVisitStageAandB(m, ws, queues[r], k, v, M_tot, pref_capture_last, (r == 0) and want_pref_taps, false, &lst[r]);

            // Stage C1a: Decode slots [0..D) KV prep
            const dkp = abi.Hix2BatchedKvPrepArgs{
                .k_raw_va = ws.k_raw_s.va,
                .v_raw_va = ws.v_raw_s.va,
                .k_state_va = m.pager.kStateVaForSeq(v, 0),
                .v_state_va = m.pager.vStateVaForSeq(v, 0),
                .k_w_va = lay.k_conv_w_va,
                .v_w_va = lay.v_conv_w_va,
                .dyn_k_va = ws.dyn_k_s.va,
                .dyn_v_va = ws.dyn_v_s.va,
                .kv_pool_va = pvis.kv_pool_va,
                .block_table_va = m.pager.blockTableVaForSeq(v, 0),
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .m_batch = D_u32,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
                .window = ve.window,
                .kv_mode = @intFromEnum(kv_mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .max_l_blocks = max_l_blocks,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rms_eps = cfg.rms_norm_eps,
            };
            try m.device.submitKernel(queues[r], rk.kv_prep_paged, .{ nkv, D_u32, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&dkp), null);

            // Stage C1b: Prefill chunk [D..D+P) KV prep + state commit
            const pkp = abi.Hix2PrefillKvPrepArgs{
                .k_raw_va = ws.k_raw_s.va + pref_kv_off_u16,
                .v_raw_va = ws.v_raw_s.va + pref_kv_off_u16,
                .k_state_va = pvis.k_state_va,
                .v_state_va = pvis.v_state_va,
                .k_w_va = lay.k_conv_w_va,
                .v_w_va = lay.v_conv_w_va,
                .dyn_k_va = ws.dyn_k_s.va + pref_dyn_off_f32,
                .dyn_v_va = ws.dyn_v_s.va + pref_dyn_off_f32,
                .kv_pool_va = pvis.kv_pool_va,
                .block_table_va = pvis.block_table_va,
                .m_tokens = P_u32,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
                .seq_pos_start = pref_pos_u32,
                .window = ve.window,
                .kv_mode = @intFromEnum(kv_mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rms_eps = cfg.rms_norm_eps,
            };
            try m.device.submitKernel(queues[r], k.kv_prep_paged, .{ nkv, P_u32, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&pkp), null);

            const pkvc = abi.Hix2PrefillKvStateCommitArgs{
                .k_raw_va = ws.k_raw_s.va + pref_kv_off_u16,
                .v_raw_va = ws.v_raw_s.va + pref_kv_off_u16,
                .k_state_va = pvis.k_state_va,
                .v_state_va = pvis.v_state_va,
                .m_tokens = P_u32,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], k.kv_state_commit, .{ nkv, 1, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&pkvc), null);

            // Stage C2+C3a: Decode attention [0..D) into ws.attn_out_s[0..D)
            var max_splits_launch: u32 = 1;
            for (dec_pos) |sp| {
                const lo_tok: u32 = if (ve.window > 0 and sp >= ve.window) (sp - ve.window + 1) else 0;
                const sk = decode.computeSplitKv(sp, ve.window);
                const base_lo = (lo_tok / sk) * sk;
                const ns = if (sp >= base_lo) ((sp - base_lo) / sk + 1) else 1;
                if (ns > max_splits_launch) max_splits_launch = ns;
            }
            if (max_splits_launch > rs.max_splits) return error.OutOfMemory;

            const dsp = abi.Hix2BatchedAttnSplitArgs{
                .q_raw_va = ws.q_raw_s.va,
                .q_scale_va = lay.q_scale_va,
                .rel_raw_va = ws.rel_raw_s.va,
                .rel_scale_va = lay.rel_scale_va,
                .rel_proj_t_va = lay.rel_proj_t_va,
                .kv_pool_va = pvis.kv_pool_va,
                .block_table_va = m.pager.blockTableVaForSeq(v, 0),
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .split_m_va = rs.split_m_va,
                .split_l_va = rs.split_l_va,
                .split_o_va = rs.split_o_va,
                .m_batch = D_u32,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = ve.window,
                .kv_mode = @intFromEnum(kv_mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .max_l_blocks = max_l_blocks,
                .max_splits = rs.max_splits,
                .pad = 0,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            };
            try m.device.submitKernel(queues[r], rk.rel_attn_split, .{ nh, max_splits_launch, D_u32 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&dsp), null);

            const drd = abi.Hix2BatchedAttnReduceArgs{
                .split_m_va = rs.split_m_va,
                .split_l_va = rs.split_l_va,
                .split_o_va = rs.split_o_va,
                .sinks_va = ws.sinks_s.va,
                .gate_raw_va = ws.gate_raw_s.va,
                .seq_pos_va = rs.seq_pos_va,
                .out_va = ws.attn_out_s.va,
                .m_batch = D_u32,
                .num_heads = nh,
                .head_dim = hd,
                .window = ve.window,
                .max_splits = rs.max_splits,
                .override_num_splits = 0,
            };
            try m.device.submitKernel(queues[r], rk.rel_attn_reduce, .{ nh, D_u32, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&drd), null);

            // Stage C2+C3b: Prefill Tiled FlashAttention [D..D+P) into ws.attn_out_s[D..D+P)
            if (l3_cfg.num_splits == 1) {
                const at_args = abi.Hix2PrefillAttnArgs{
                    .q_raw_va = ws.q_raw_s.va + pref_q_off_u16,
                    .q_scale_va = lay.q_scale_va,
                    .rel_raw_va = ws.rel_raw_s.va + pref_rel_off_u16,
                    .rel_scale_va = lay.rel_scale_va,
                    .rel_proj_t_va = lay.rel_proj_t_va,
                    .sinks_va = ws.sinks_s.va + pref_sink_off_f32,
                    .gate_raw_va = ws.gate_raw_s.va + pref_q_off_u16,
                    .kv_pool_va = pvis.kv_pool_va,
                    .block_table_va = pvis.block_table_va,
                    .out_va = ws.attn_out_s.va + pref_q_off_u16,
                    .m_tokens = P_u32,
                    .seq_pos_start = pref_pos_u32,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = hd,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = ve.window,
                    .kv_mode = @intFromEnum(kv_mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .pad = 0,
                };
                const attn_k = if (kv_mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
                try m.device.submitKernel(queues[r], attn_k, .{ q_tiles, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at_args), null);
            } else {
                const sp_args = abi.Hix2PrefillAttnSplitArgs{
                    .q_raw_va = ws.q_raw_s.va + pref_q_off_u16,
                    .q_scale_va = lay.q_scale_va,
                    .rel_raw_va = ws.rel_raw_s.va + pref_rel_off_u16,
                    .rel_scale_va = lay.rel_scale_va,
                    .rel_proj_t_va = lay.rel_proj_t_va,
                    .sinks_va = ws.sinks_s.va + pref_sink_off_f32,
                    .gate_raw_va = ws.gate_raw_s.va + pref_q_off_u16,
                    .kv_pool_va = pvis.kv_pool_va,
                    .block_table_va = pvis.block_table_va,
                    .out_va = ws.attn_out_s.va + pref_q_off_u16,
                    .split_o_va = ws.split_o_s.va,
                    .split_m_va = ws.split_m_s.va,
                    .split_l_va = ws.split_l_s.va,
                    .m_tokens = P_u32,
                    .seq_pos_start = pref_pos_u32,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = hd,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = ve.window,
                    .kv_mode = @intFromEnum(kv_mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .num_splits = l3_cfg.num_splits,
                    .tiles_per_split = l3_cfg.tiles_per_split,
                    .pad = 0,
                };
                const split_k = if (kv_mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
                try m.device.submitKernel(queues[r], split_k, .{ q_tiles, nkv, l3_cfg.num_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_args), null);

                const cb_args = abi.Hix2PrefillAttnCombineArgs{
                    .split_o_va = ws.split_o_s.va,
                    .split_m_va = ws.split_m_s.va,
                    .split_l_va = ws.split_l_s.va,
                    .sinks_va = ws.sinks_s.va + pref_sink_off_f32,
                    .gate_raw_va = ws.gate_raw_s.va + pref_q_off_u16,
                    .out_va = ws.attn_out_s.va + pref_q_off_u16,
                    .m_tokens = P_u32,
                    .num_heads = nh,
                    .head_dim = hd,
                    .num_splits = l3_cfg.num_splits,
                    .out_stride = q_ch,
                    .pad = 0,
                };
                try m.device.submitKernel(queues[r], k.attn_l3_combine, .{ P_u32, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_args), null);
            }

            // Stage D1: Unified O_proj across D + P tokens
            const o_seg = [_]abi.Hix2DenseGemmSeg{
                .{ .x_va = ws.attn_out_s.va, .w_va = lay.w_o_va, .out_va = ws.o_out_s.va, .g_begin = 0, .g_end = 0, .n_rows = H, .ldx = q_ch, .ldo = H, .out_f32 = 0 },
            };
            try submitDenseGemm(m.device, queues[r], k, M_u32, q_ch, &o_seg, false);
        }

        if (w > 1) {
            try tp_group.?.allReduceF16(o_out_vas[0..w], o_out_vas[0..w], M_tot * H, queues[0..w], sigs[0..w]);
        }

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const rs = scratches[r];
            const k = kernels[r];
            const rk = r_kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const pvis = adjustedVisitDesc(m, v, pref_seq_idx, kv_ch);
            const bs_stride: u32 = @intCast(ws.max_chunk * H);

            // Stage D2a: Decode post_attn SConv [0..D)
            const dscr = abi.Hix2BatchedSconvResArgs{
                .o_out_va = ws.o_out_s.va,
                .attn_state_va = m.pager.attnStateVaForSeq(v, 0),
                .conv_w_va = lay.post_attn_conv_w_va,
                .hidden_va = ws.hidden_s.va,
                .residual_va = ws.residual_s.va,
                .block_states_va = ws.block_states_s.va,
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .m_batch = D_u32,
                .hidden_size = H,
                .is_boundary = lay.is_boundary,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], rk.sconv_res, .{ h_grid, D_u32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dscr), null);

            // Stage D2b: Prefill post_attn SConv + state commit [D..D+P)
            const pscr = abi.Hix2PrefillSconvResArgs{
                .o_out_va = ws.o_out_s.va + pref_h_off_u16,
                .attn_state_va = pvis.attn_state_va,
                .conv_w_va = lay.post_attn_conv_w_va,
                .post_attn_va = ws.post_attn_s.va + pref_h_off_f32,
                .hidden_va = ws.hidden_s.va + pref_h_off_f32,
                .residual_va = ws.residual_s.va + pref_h_off_f32,
                .block_states_va = ws.block_states_s.va + pref_h_off_f32,
                .m_tokens = P_u32,
                .hidden_size = H,
                .seq_pos_start = pref_pos_u32,
                .is_boundary = lay.is_boundary,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
            };
            try m.device.submitKernel(queues[r], k.sconv_residual, .{ h_grid, p32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscr), null);
            const pscom = SconvCommitArgs{
                .src_f16_va = ws.o_out_s.va + pref_h_off_u16,
                .state_f32_va = pvis.attn_state_va,
                .m_tokens = P_u32,
                .hidden_size = H,
            };
            try m.device.submitKernel(queues[r], k.sconv_state_commit_f16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscom), null);

            if (lay.is_boundary != 0) lst[r].n_blocks += 1;

            // Shared Stage D3 + D4 across all D + P tokens; Stage E splits decode [0..D) on exact HI2 MoE
            // and prefill [D..D+P) on high-throughput A8 MoE before fused weighted sum + TP reduction.
            try submitVisitD3AndRouter(m, ws, queues[r], k, v, M_tot, lst[r].n_blocks);

            const emod = lay.expert_mod;
            const inter: u32 = m.inter_local;
            const d_pairs: u32 = D_u32 * top_k;
            const d_grp = abi.Hix2BatchedMoeGroupArgs{
                .router_ids_va = ws.router_ids_s.va,
                .active_experts_va = rs.active_experts_va,
                .expert_offsets_va = rs.expert_offsets_va,
                .expert_pairs_va = rs.expert_pairs_va,
                .num_active_va = rs.num_active_va,
                .m_batch = D_u32,
                .top_k = top_k,
                .expert_mod = emod,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], rk.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_grp), null);

            const d_fw1 = abi.Hix2BatchedMoeFwhtArgs{
                .x_va = ws.ln2_s.va,
                .experts_desc_va = lay.experts_w13_va,
                .router_ids_va = ws.router_ids_s.va,
                .y_rot_va = rs.x_rot_va,
                .pairs = d_pairs,
                .x_src_div = top_k,
                .expert_mod = emod,
                .k_len = H,
                .k_pad = H,
                .use_swiglu = 0,
                .gate_cap = cfg.mlp_gate_softcap,
                .up_cap = cfg.mlp_up_softcap,
                .col_off = 0,
                .act_off = 0,
            };
            try m.device.submitKernel(queues[r], rk.moe_fwht_scale, .{ d_pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_fw1), null);

            const d_hm1 = abi.Hix2BatchedHi2MoeArgs{
                .x_rot_va = rs.x_rot_va,
                .experts_desc_va = lay.experts_w13_va,
                .active_experts_va = rs.active_experts_va,
                .expert_offsets_va = rs.expert_offsets_va,
                .expert_pairs_va = rs.expert_pairs_va,
                .num_active_va = rs.num_active_va,
                .out_f16_va = rs.gu_va,
                .out_stride = 2 * inter,
                .max_row_tiles = rs.max_tiles_w13,
                .pad0 = 0,
                .pad1 = 0,
            };
            try m.device.submitKernel(queues[r], rk.hi2_moe, .{ rs.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_hm1), null);
            if (lay.experts_w3_va != 0) {
                var d_hm1_w3 = d_hm1;
                d_hm1_w3.experts_desc_va = lay.experts_w3_va;
                try m.device.submitKernel(queues[r], rk.hi2_moe, .{ rs.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_hm1_w3), null);
            }

            const d_fw2 = abi.Hix2BatchedMoeFwhtArgs{
                .x_va = rs.gu_va,
                .experts_desc_va = lay.experts_w2_va,
                .router_ids_va = ws.router_ids_s.va,
                .y_rot_va = rs.x_rot_va,
                .pairs = d_pairs,
                .x_src_div = 1,
                .expert_mod = emod,
                .k_len = inter,
                .k_pad = m.tp_k_pad,
                .use_swiglu = 1,
                .gate_cap = cfg.mlp_gate_softcap,
                .up_cap = cfg.mlp_up_softcap,
                .col_off = m.tp_col_off,
                .act_off = m.tp_act_off,
            };
            try m.device.submitKernel(queues[r], rk.moe_fwht_scale, .{ d_pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_fw2), null);

            const d_hm2 = abi.Hix2BatchedHi2MoeArgs{
                .x_rot_va = rs.x_rot_va,
                .experts_desc_va = lay.experts_w2_va,
                .active_experts_va = rs.active_experts_va,
                .expert_offsets_va = rs.expert_offsets_va,
                .expert_pairs_va = rs.expert_pairs_va,
                .num_active_va = rs.num_active_va,
                .out_f16_va = ws.expert_outs_s.va,
                .out_stride = H,
                .max_row_tiles = rs.max_tiles_w2,
                .pad0 = 0,
                .pad1 = 0,
            };
            try m.device.submitKernel(queues[r], rk.hi2_moe, .{ rs.max_tiles_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_hm2), null);

            try submitVisitMoEA8Prefill(m, ws, queues[r], k, v, D_len, P_len);

            const mws_k = k.moe_weighted_sum_f32 orelse return error.KernelNotLoaded;
            const mw = MoeWeightedSumF16Args{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .out_f16_va = ws.post_attn_s.va,
                .m_tokens = M_u32,
                .hidden_size = H,
                .top_k = top_k,
            };
            try m.device.submitKernel(queues[r], mws_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null);
        }

        if (w > 1) {
            try tp_group.?.allReduceF32(post_attn_vas[0..w], post_attn_vas[0..w], M_tot * H, queues[0..w], sigs[0..w]);
        }

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const rs = scratches[r];
            const k = kernels[r];
            const rk = r_kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const pvis = adjustedVisitDesc(m, v, pref_seq_idx, kv_ch);
            const bs_stride: u32 = @intCast(ws.max_chunk * H);

            // Decode post_mlp SConv + residual [0..D)
            const dmlp = abi.Hix2BatchedSconvResArgs{
                .o_out_va = ws.post_attn_s.va,
                .attn_state_va = m.pager.mlpStateVaForSeq(v, 0),
                .conv_w_va = lay.post_mlp_conv_w_va,
                .hidden_va = ws.hidden_s.va,
                .residual_va = ws.residual_s.va,
                .block_states_va = ws.block_states_s.va,
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .m_batch = D_u32,
                .hidden_size = H,
                .is_boundary = 0,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], rk.sconv_res_f32, .{ h_grid, D_u32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dmlp), null);

            // Prefill post_mlp SConv + state commit [D..D+P)
            const scr_k = k.sconv_residual_f32 orelse return error.KernelNotLoaded;
            const pmlp = abi.Hix2PrefillSconvResArgs{
                .o_out_va = ws.post_attn_s.va + pref_h_off_f32,
                .attn_state_va = pvis.mlp_state_va,
                .conv_w_va = lay.post_mlp_conv_w_va,
                .post_attn_va = 0,
                .hidden_va = ws.residual_s.va + pref_h_off_f32,
                .residual_va = ws.hidden_s.va + pref_h_off_f32,
                .block_states_va = ws.block_states_s.va + pref_h_off_f32,
                .m_tokens = P_u32,
                .hidden_size = H,
                .seq_pos_start = pref_pos_u32,
                .is_boundary = 0,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
            };
            try m.device.submitKernel(queues[r], scr_k, .{ h_grid, p32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pmlp), null);

            const scom_k = k.sconv_state_commit_f32 orelse return error.KernelNotLoaded;
            const pscom_f32 = SconvCommitArgs{
                .src_f16_va = ws.post_attn_s.va + pref_h_off_f32,
                .state_f32_va = pvis.mlp_state_va,
                .m_tokens = P_u32,
                .hidden_size = H,
            };
            try m.device.submitKernel(queues[r], scom_k, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscom_f32), null);
        }
    }

    // Final AttnRes + RMSNorm + Unified LM Head for D decode tokens (+ last prefill token if pref_capture_last)
    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        const rs = scratches[r];
        const k = kernels[r];
        const bs_stride: u32 = @intCast(ws.max_chunk * H);
        const v_loc: u32 = m.vocab_local;

        const far_dec = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va,
            .partial_va = ws.hidden_s.va,
            .query_va = m.final_ar_q_va,
            .norm_w_va = 0,
            .out_f32_va = ws.ar_qkv_s.va,
            .out_f16_va = 0,
            .m_tokens = D_u32,
            .n_blocks = lst[r].n_blocks,
            .num_queries = 1,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernel(queues[r], k.attn_res, .{ D_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far_dec), null);

        if (pref_capture_last) {
            const last_off = @as(u64, M_tot - 1) * H * @sizeOf(f32);
            const far_pref = abi.Hix2PrefillAttnResArgs{
                .block_states_va = ws.block_states_s.va + last_off,
                .partial_va = ws.hidden_s.va + last_off,
                .query_va = m.final_ar_q_va,
                .norm_w_va = 0,
                .out_f32_va = ws.ar_qkv_s.va + @as(u64, D_len) * H * @sizeOf(f32),
                .out_f16_va = 0,
                .m_tokens = 1,
                .n_blocks = lst[r].n_blocks,
                .num_queries = 1,
                .hidden_size = H,
                .block_stride_elems = bs_stride,
                .tok_stride_elems = 0,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far_pref), null);
        }

        for (0..lm_m) |ti| {
            const is_pref_last = pref_capture_last and (ti == D_len);
            const wt: u32 = if (r == 0 and is_pref_last and want_pref_taps) 1 else 0;
            const tap_va: u64 = if (wt != 0) (m.taps_bf16_slice.va + 3 * H * @sizeOf(u16)) else 0;
            const fn_args = abi.Hix2PrefillFinalNormArgs{
                .in_f32_va = ws.ar_qkv_s.va + @as(u64, ti) * H * @sizeOf(f32),
                .norm_w_va = m.final_norm_w_va,
                .out_f16_va = rs.hq_va + @as(u64, ti) * H * @sizeOf(u16),
                .tap_bf16_va = tap_va,
                .hidden_size = H,
                .write_tap = wt,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernel(queues[r], k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null);
        }

        const lm_seg = [_]abi.Hix2DenseGemmSeg{
            .{ .x_va = rs.hq_va, .w_va = m.lm_head_w_va, .out_va = rs.logits_va, .g_begin = 0, .g_end = 0, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
        };
        try submitDenseGemm(m.device, queues[r], k, lm_m_u32, H, &lm_seg, true);

        if (w == 1) {
            for (0..lm_m) |ti| {
                const is_pref_last = pref_capture_last and (ti == D_len);
                const sp = if (is_pref_last) pref_sampling else dec_sampling[ti];
                const step_idx: u64 = if (is_pref_last) (pref_pos + P_len) else dec_pos[ti];
                const l_va = rs.logits_va + @as(u64, ti) * v_loc * @sizeOf(f32);
                const o_va = rs.out_tok_va + @as(u64, ti) * @sizeOf(u32);
                const end_sig: ?*hal.Signal = if (ti + 1 == lm_m) &sigs[0] else null;
                if (sp.temperature > 0.0) {
                    const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
                    const s_args = abi.Hix2SampleLogitsArgs{
                        .logits_va = l_va,
                        .out_tok_va = o_va,
                        .vocab_size = v_loc,
                        .top_k = sp.top_k,
                        .softcap = SOFTCAP,
                        .temperature = sp.temperature,
                        .top_p = sp.top_p,
                        .rand_u01 = randU01FromSeed(sp.seed, step_idx),
                    };
                    try m.device.submitKernel(queues[0], sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig);
                } else {
                    const sc_args = abi.Hix2SoftcapArgmaxArgs{
                        .logits_va = l_va,
                        .out_tok_va = o_va,
                        .vocab_size = v_loc,
                        .softcap = SOFTCAP,
                    };
                    try m.device.submitKernel(queues[0], k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig);
                }
            }
        } else {
            const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
            for (0..lm_m) |ti| {
                const sav = SoftcapArgmaxValArgs{
                    .logits_va = rs.logits_va + @as(u64, ti) * v_loc * @sizeOf(f32),
                    .out_val_va = rs.argmax_val_va + @as(u64, ti) * @sizeOf(f32),
                    .out_idx_va = rs.argmax_idx_va + @as(u64, ti) * @sizeOf(u32),
                    .vocab_size = v_loc,
                    .softcap = SOFTCAP,
                };
                try m.device.submitKernel(queues[r], sav_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null);
            }
        }
    }

    if (w > 1) {
        try tp_group.?.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], lm_m, queues[0..w], sigs[0..w]);
    } else {
        try models[0].device.waitSignal(queues[0], &sigs[0], 60_000_000_000);
    }

    var tok_buf: [65]u32 = undefined;
    try models[0].device.copyD2H(std.mem.sliceAsBytes(tok_buf[0..lm_m]), scratches[0].buf, scratches[0].out_tok_off);
    @memcpy(out_dec_tokens, tok_buf[0..D_len]);
    if (out_pref_token) |pt| {
        if (pref_capture_last) pt.* = tok_buf[D_len];
    }
    if (out_pref_taps_bf16) |ot| {
        if (pref_capture_last) {
            try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), models[0].arena.buf, models[0].taps_bf16_slice.offset);
        }
    }
    if (out_lm_logits) |olg| {
        const v_full = models[0].vocab_size;
        for (0..w) |r| {
            const m = models[r];
            const rs = scratches[r];
            for (0..lm_m) |ti| {
                const dst = olg[ti * v_full + m.vocab_start .. ti * v_full + m.vocab_start + m.vocab_local];
                try m.device.copyD2H(std.mem.sliceAsBytes(dst), rs.buf, rs.logits_off + ti * @as(usize, m.vocab_local) * @sizeOf(f32));
            }
        }
    }
}

pub fn runRaggedStep48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    rs: RaggedDecodeScratch,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    rk: RaggedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dec_tokens: []const u32,
    dec_pos: []const u32,
    dec_seq_ids: []const u32,
    dec_sampling: []const SamplingParams,
    pref_seq_idx: usize,
    pref_pos: usize,
    pref_tokens: []const u32,
    pref_capture_last: bool,
    pref_vis_embeds_va: ?u64,
    pref_vis_pos_va: ?u64,
    pref_vis_count: u32,
    pref_sampling: SamplingParams,
    out_dec_tokens: []u32,
    out_pref_token: ?*u32,
    out_pref_taps_bf16: ?[]u16,
    out_lm_logits: ?[]f32,
) !void {
    const models_arr = [_]*decode.MegaModel{m};
    const ws_arr = [_]*PrefillWorkspace{ws};
    const rs_arr = [_]RaggedDecodeScratch{rs};
    const q_arr = [_]hal.QueueHandle{q};
    var sig_arr = [_]hal.Signal{sig.*};
    defer sig.* = sig_arr[0];
    const k_arr = [_]Phase3Kernels{k};
    const rk_arr = [_]RaggedDecodeKernels{rk};
    var vis_e_arr = [_]u64{pref_vis_embeds_va orelse 0};
    var vis_p_arr = [_]u64{pref_vis_pos_va orelse 0};

    return runRaggedStep48VisitTp(
        &models_arr,
        &ws_arr,
        &rs_arr,
        &q_arr,
        &sig_arr,
        &k_arr,
        &rk_arr,
        null,
        kv_mode,
        dec_tokens,
        dec_pos,
        dec_seq_ids,
        dec_sampling,
        pref_seq_idx,
        pref_pos,
        pref_tokens,
        pref_capture_last,
        if (pref_vis_count > 0) &vis_e_arr else null,
        if (pref_vis_count > 0) &vis_p_arr else null,
        pref_vis_count,
        pref_sampling,
        out_dec_tokens,
        out_pref_token,
        out_pref_taps_bf16,
        out_lm_logits,
    );
}

// ---------------------------------------------------------------------------
// Phase 3 Parity (L=64 Prefill + seq_pos=64 Decode Handoff vs HIX2P3R2)
// ---------------------------------------------------------------------------

const Phase3TorchRef = struct {
    in_tok: [3]u32,
    out_tok: [3]u32,
    logits: [3][]f32,
    taps: [3][]u16,

    fn deinit(self: *Phase3TorchRef, allocator: std.mem.Allocator) void {
        for (0..3) |i| {
            allocator.free(self.logits[i]);
            allocator.free(self.taps[i]);
        }
    }
};

fn loadPhase3TorchRef(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Phase3TorchRef {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(32 * 1024 * 1024));
    defer allocator.free(raw);
    if (raw.len < 28 or !std.mem.eql(u8, raw[0..8], "HIX2P3R2")) return error.InvalidFixture;
    const plen = std.mem.readInt(u32, raw[8..12], .little);
    const vocab = std.mem.readInt(u32, raw[12..16], .little);
    const hidden = std.mem.readInt(u32, raw[16..20], .little);
    const ntaps = std.mem.readInt(u32, raw[20..24], .little);
    const nrec = std.mem.readInt(u32, raw[24..28], .little);
    if (plen != 64 or vocab != VOCAB_SIZE or hidden != cfg.hidden_size or ntaps != NUM_TAPS or nrec != 3) return error.InvalidFixture;

    var res: Phase3TorchRef = undefined;
    var off: usize = 28;
    const lg_bytes = VOCAB_SIZE * @sizeOf(f32);
    const tap_bytes = NUM_TAPS * cfg.hidden_size * @sizeOf(u16);
    var inited: usize = 0;
    errdefer {
        for (0..inited) |i| {
            allocator.free(res.logits[i]);
            allocator.free(res.taps[i]);
        }
    }
    for (0..3) |i| {
        res.in_tok[i] = std.mem.readInt(u32, raw[off..][0..4], .little);
        res.out_tok[i] = std.mem.readInt(u32, raw[off + 4 ..][0..4], .little);
        off += 8;
        res.logits[i] = try allocator.alloc(f32, VOCAB_SIZE);
        res.taps[i] = try allocator.alloc(u16, NUM_TAPS * cfg.hidden_size);
        inited = i + 1;
        @memcpy(std.mem.sliceAsBytes(res.logits[i]), raw[off .. off + lg_bytes]);
        off += lg_bytes;
        @memcpy(std.mem.sliceAsBytes(res.taps[i]), raw[off .. off + tap_bytes]);
        off += tap_bytes;
    }
    return res;
}

fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

fn cosineSimilarityBf16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |xb, yb| {
        const fx: f64 = @as(f32, @bitCast(@as(u32, xb) << 16));
        const fy: f64 = @as(f32, @bitCast(@as(u32, yb) << 16));
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) (dot / denom) else 0.0;
}

fn rankInLogits(logits: []const f32, tok: u32) usize {
    const val = logits[tok];
    var rank: usize = 1;
    for (logits) |v| {
        if (v > val) rank += 1;
    }
    return rank;
}

fn testPrefillParityAndHandoff(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    io: std.Io,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    out: anytype,
    dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
) !void {
    const a = m.allocator;
    const H = cfg.hidden_size;
    const L: usize = 64;
    var prompt: [L]u32 = undefined;
    for (0..L) |i| prompt[i] = @intCast(42 + (i * 7) % 1000);

    var tref_opt: ?Phase3TorchRef = if (torch_ref_path) |rp| try loadPhase3TorchRef(a, io, rp) else null;
    defer if (tref_opt) |*tr| tr.deinit(a);

    const p_logits = try a.alloc(f32, VOCAB_SIZE);
    defer a.free(p_logits);
    const p_taps = try a.alloc(u16, NUM_TAPS * H);
    defer a.free(p_taps);
    var tok_64: u32 = 0;

    try runPrefill48Visit(m, ws, q, sig, k, .fp16, &prompt, L, p_logits, p_taps, &tok_64);
    try dump_acc.appendSlice(a, std.mem.asBytes(&tok_64));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(p_logits));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(p_taps));

    // Seamless Decode Handoff at seq_pos = 64 using persistent KV + SConv state from L=64 prefill
    const handoff_in_tok: u32 = if (tref_opt) |tr| tr.in_tok[1] else tok_64;
    const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));
    const launch_args = abi.Hix2MegaLaunchArgs{ .state_va = m.state_slice.va };
    @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
    var active = true;
    try m.device.submitKernel(q, k.decode_megakernel, .{ m.mega_ctas, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&launch_args), sig);
    defer if (active) decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, 1);

    pkt.seq_pos = 64;
    pkt.token_id = handoff_in_tok;
    pkt.kv_mode = @intFromEnum(PagerMod.KvCacheMode.fp16);
    pkt.num_visits = abi.HIX2_NUM_VISITS;
    pkt.vocab_size = VOCAB_SIZE;
    pkt.capture_taps = 1;
    pkt.softcap = SOFTCAP;
    pkt.out_logits_va = m.out_logits_slice.va;
    pkt.taps_bf16_va = m.taps_bf16_slice.va;
    @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);
    decode.writeRingDoorbell(pkt, 1);
    try decode.pollRingComplete(pkt, 1, 10_000_000_000);
    const tok_65 = pkt.out_token_id;
    decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, 2);
    active = false;

    const d_logits = try a.alloc(f32, VOCAB_SIZE);
    defer a.free(d_logits);
    const d_taps = try a.alloc(u16, NUM_TAPS * H);
    defer a.free(d_taps);
    try m.device.copyD2H(std.mem.sliceAsBytes(d_logits), m.arena.buf, m.out_logits_slice.offset);
    try m.device.copyD2H(std.mem.sliceAsBytes(d_taps), m.arena.buf, m.taps_bf16_slice.offset);
    try dump_acc.appendSlice(a, std.mem.asBytes(&tok_65));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(d_logits));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(d_taps));

    if (tref_opt) |tref| {
        // 1. FP16 Ground-Truth Quality Gate (L=64 vs tref[2])
        const st_fp16 = layer0.compareF32(p_logits, tref.logits[2]);
        const cos_fp16 = cosineSimilarityF32(p_logits, tref.logits[2]);
        const tp_cos_fp16 = cosineSimilarityBf16(p_taps, tref.taps[2]);
        const fp16_best = tref.logits[2][tref.out_tok[2]];
        const fp16_at_tok64 = tref.logits[2][tok_64];
        const rank_fp16 = rankInLogits(tref.logits[2], tok_64);
        if (cos_fp16 < 0.990 or st_fp16.rel_l2 > 0.15 or rank_fp16 > 5 or tp_cos_fp16 < 0.96) {
            try out.print("FAIL prefill_48v FP16 quality gate: tok_64={d} (fp16_top1={d}, rank={d}, gap={d:.4}) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
                tok_64, tref.out_tok[2], rank_fp16, fp16_best - fp16_at_tok64, cos_fp16, st_fp16.rel_l2, tp_cos_fp16,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] prefill_48v FP16 quality gate: tok_64={d} (fp16_top1={d}, rank={d}/5, gap={d:.4}) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
            tok_64, tref.out_tok[2], rank_fp16, fp16_best - fp16_at_tok64, cos_fp16, st_fp16.rel_l2, tp_cos_fp16,
        });

        // 2. PyTorch A8 Distribution Parity (L=64 vs tref[0])
        const st_p = layer0.compareF32(p_logits, tref.logits[0]);
        const cos_p = cosineSimilarityF32(p_logits, tref.logits[0]);
        const rank_p = rankInLogits(tref.logits[0], tok_64);
        if (cos_p < 0.985 or st_p.rel_l2 > 0.16 or rank_p > 5) {
            try out.print("FAIL prefill_48v L=64 A8 parity: tok_64={d} (torch_a8={d}, rank={d}) cos_sim={d:.6} logits_rel_l2={e:.3}\n", .{
                tok_64, tref.out_tok[0], rank_p, cos_p, st_p.rel_l2,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] prefill_48v (L=64, A8 parity): tok_64={d} (torch_a8={d}, rank={d}/5) cos_sim={d:.6} logits_rel_l2={e:.3}\n", .{
            tok_64, tref.out_tok[0], rank_p, cos_p, st_p.rel_l2,
        });

        // 3. Decode Handoff Parity (pos=64 over 64-token paged KV + SConv state vs tref[1])
        const st_d = layer0.compareF32(d_logits, tref.logits[1]);
        const cos_d = cosineSimilarityF32(d_logits, tref.logits[1]);
        const tp_d_cos = cosineSimilarityBf16(d_taps, tref.taps[1]);
        const rank_d = rankInLogits(tref.logits[1], tok_65);
        if (cos_d < 0.990 or st_d.rel_l2 > 0.16 or tp_d_cos < 0.96 or rank_d > 5) {
            try out.print("FAIL decode_handoff pos=64 parity (in={d}): got={d} (torch={d}, rank={d}) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
                handoff_in_tok, tok_65, tref.out_tok[1], rank_d, cos_d, st_d.rel_l2, tp_d_cos,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] decode_handoff (pos=64 from prefill KV/conv, in={d}): tok_65={d} (torch={d}, rank={d}/5) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
            handoff_in_tok, tok_65, tref.out_tok[1], rank_d, cos_d, st_d.rel_l2, tp_d_cos,
        });
    } else {
        try out.print("[PASS] prefill_48v (L=64): tok_64={d}, decode_handoff tok_65={d}\n", .{ tok_64, tok_65 });
    }
    try out.flush();
}

fn benchPrefillThroughput(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    prompt_len: usize,
    chunk_size: usize,
    out: anytype,
) !void {
    const a = m.allocator;
    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast(42 + (i * 7) % 1000);

    var out_tok: u32 = 0;
    // 1 warmup run
    try runPrefill48Visit(m, ws, q, sig, k, .fp16, prompt, chunk_size, null, null, &out_tok);

    const n_iters: usize = if (prompt_len >= 65536) 1 else 3;
    var best_ns: i128 = std.math.maxInt(i128);
    var times_ns: [3]i128 = undefined;
    for (0..n_iters) |it| {
        const t0 = decode.nowNs();
        try runPrefill48Visit(m, ws, q, sig, k, .fp16, prompt, chunk_size, null, null, &out_tok);
        const dt = decode.nowNs() - t0;
        times_ns[it] = dt;
        if (dt < best_ns) best_ns = dt;
    }
    std.mem.sort(i128, times_ns[0..n_iters], {}, std.sort.asc(i128));
    const p50_ms = @as(f64, @floatFromInt(times_ns[n_iters / 2])) / 1.0e6;
    const min_ms = @as(f64, @floatFromInt(best_ns)) / 1.0e6;
    const tok_s = @as(f64, @floatFromInt(prompt_len)) * 1000.0 / p50_ms;
    const max_tok_s = @as(f64, @floatFromInt(prompt_len)) * 1000.0 / min_ms;
    try out.print("[BENCH] prefill_48v (c=1, L={d}, chunk={d}, fp16): min={d:.2} ms ({d:.1} tok/s)  p50={d:.2} ms ({d:.1} tok/s)  tok={d}\n", .{
        prompt_len, chunk_size, min_ms, max_tok_s, p50_ms, tok_s, out_tok,
    });
    try out.flush();
    const min_floor: f64 = if (prompt_len <= 16384) 1500.0 else 600.0;
    if (tok_s < min_floor) {
        try out.print("FAIL prefill throughput {d:.1} tok/s < {d:.1} tok/s floor for L={d}\n", .{ tok_s, min_floor, prompt_len });
        return error.ThroughputBelowFloor;
    }
}

fn testPrefillAttnTiled(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const M: usize = 32;
    const seq_pos_start: usize = 1100;
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const max_seq: usize = 1280;
    const max_blocks: usize = (max_seq + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE;

    const seed: u64 = 0xB319_0001;
    const q_raw = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(q_raw);
    const k_raw = try allocator.alloc(u16, M * kv_ch);
    defer allocator.free(k_raw);
    const v_raw = try allocator.alloc(u16, M * kv_ch);
    defer allocator.free(v_raw);
    const gate_raw = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(gate_raw);
    const rel_raw = try allocator.alloc(u16, M * nh * cfg.d_rel);
    defer allocator.free(rel_raw);
    const sinks = try allocator.alloc(f32, M * nh);
    defer allocator.free(sinks);
    const dyn_k = try allocator.alloc(f32, M * nkv * 4);
    defer allocator.free(dyn_k);
    const dyn_v = try allocator.alloc(f32, M * nkv * 4);
    defer allocator.free(dyn_v);
    const q_scale = try allocator.alloc(f32, q_ch);
    defer allocator.free(q_scale);
    const rel_scale = try allocator.alloc(f32, nh * cfg.d_rel);
    defer allocator.free(rel_scale);
    const rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
    defer allocator.free(rel_proj_t);
    const k_conv_w = try allocator.alloc(f32, 4 * kv_ch);
    defer allocator.free(k_conv_w);
    const v_conv_w = try allocator.alloc(f32, 4 * kv_ch);
    defer allocator.free(v_conv_w);
    const k_state_init = try allocator.alloc(f32, 3 * kv_ch);
    defer allocator.free(k_state_init);
    const v_state_init = try allocator.alloc(f32, 3 * kv_ch);
    defer allocator.free(v_state_init);
    const hist_f16 = try allocator.alloc(u16, seq_pos_start * nkv * 2 * D);
    defer allocator.free(hist_f16);

    for (q_raw, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 1, i, 1.0 / 64.0);
    for (k_raw, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 2, i, 1.0 / 64.0);
    for (v_raw, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 3, i, 1.0 / 64.0);
    for (gate_raw, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 4, i, 1.0 / 64.0);
    for (rel_raw, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 5, i, 1.0 / 64.0);
    for (sinks, 0..) |*d, i| d.* = layer0.detF32(seed +% 6, i, 1.0 / 64.0);
    for (dyn_k, 0..) |*d, i| d.* = layer0.detF32(seed +% 7, i, 1.0 / 128.0);
    for (dyn_v, 0..) |*d, i| d.* = layer0.detF32(seed +% 8, i, 1.0 / 128.0);
    for (q_scale, 0..) |*d, i| d.* = 1.0 + layer0.detF32(seed +% 9, i, 1.0 / 512.0);
    for (rel_scale, 0..) |*d, i| d.* = 1.0 + layer0.detF32(seed +% 10, i, 1.0 / 512.0);
    for (rel_proj_t, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 11, i, 1.0 / 512.0);
    for (k_conv_w, 0..) |*d, i| d.* = layer0.detF32(seed +% 12, i, 1.0 / 256.0);
    for (v_conv_w, 0..) |*d, i| d.* = layer0.detF32(seed +% 13, i, 1.0 / 256.0);
    for (k_state_init, 0..) |*d, i| d.* = layer0.detF32(seed +% 14, i, 1.0 / 128.0);
    for (v_state_init, 0..) |*d, i| d.* = layer0.detF32(seed +% 15, i, 1.0 / 128.0);
    for (hist_f16, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 16, i, 1.0 / 64.0);

    const blk_tbl = try allocator.alloc(u32, max_blocks);
    defer allocator.free(blk_tbl);
    for (0..max_blocks) |b| blk_tbl[b] = @intCast((b * 29 + 7) % max_blocks);

    var arena = try ArenaMod.VramArena.init(device, 0, 16 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const qs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_scale), 64);
    const rs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_scale), 64);
    const rp_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_proj_t), 64);
    const kcw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(k_conv_w), 64);
    const vcw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(v_conv_w), 64);
    const bt_s = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 64);
    const q_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_raw), 64);
    const k_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(k_raw), 64);
    const v_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(v_raw), 64);
    const gate_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_raw), 64);
    const rel_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_raw), 64);
    const sinks_s = try arena.allocUpload(device, std.mem.sliceAsBytes(sinks), 64);
    const dyn_k_s = try arena.allocUpload(device, std.mem.sliceAsBytes(dyn_k), 64);
    const dyn_v_s = try arena.allocUpload(device, std.mem.sliceAsBytes(dyn_v), 64);
    const k_st_s = try arena.alloc(3 * kv_ch * @sizeOf(f32), 64);
    const v_st_s = try arena.alloc(3 * kv_ch * @sizeOf(f32), 64);
    const out_s = try arena.alloc(M * q_ch * @sizeOf(u16), 64);

    const gpu_out = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(gpu_out);
    const ref_out = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(ref_out);

    const windows = [_]u32{ cfg.sliding_window_size, 0 };
    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };

    for (windows) |win| {
        const is_dyn: u32 = if (win == 0) 1 else 0;
        for (modes) |mode| {
            const mark_mode = arena.mark();
            defer arena.reset(mark_mode);

            const rec_bytes = PagerMod.headRecordBytes(mode, D);
            const pool_bytes = max_blocks * PagerMod.BLOCK_SIZE * nkv * 2 * rec_bytes;
            const pool_s = try arena.alloc(pool_bytes, 128);
            const host_pool = try allocator.alloc(u8, pool_bytes);
            defer allocator.free(host_pool);
            @memset(host_pool, 0);

            var tmp_k: [128]f64 = undefined;
            var tmp_v: [128]f64 = undefined;
            for (0..seq_pos_start) |p| {
                const eff_p = if (win > 0) (p & (win - 1)) else p;
                const pb = blk_tbl[eff_p / PagerMod.BLOCK_SIZE];
                const sl = eff_p % PagerMod.BLOCK_SIZE;
                for (0..nkv) |kv_h| {
                    const k_slot = ((@as(usize, pb) * PagerMod.BLOCK_SIZE + sl) * nkv + kv_h) * 2;
                    const src_k = hist_f16[((p * nkv + kv_h) * 2 + 0) * D ..][0..D];
                    const src_v = hist_f16[((p * nkv + kv_h) * 2 + 1) * D ..][0..D];
                    if (mode == .fp16) {
                        @memcpy(std.mem.bytesAsSlice(u16, host_pool[k_slot * rec_bytes ..][0..rec_bytes]), src_k);
                        @memcpy(std.mem.bytesAsSlice(u16, host_pool[(k_slot + 1) * rec_bytes ..][0..rec_bytes]), src_v);
                    } else {
                        for (0..D) |d| {
                            tmp_k[d] = layer0.f16BitsToF64(src_k[d]);
                            tmp_v[d] = layer0.f16BitsToF64(src_v[d]);
                        }
                        decode.quantizeHeadInt8Per32(&tmp_k, D, host_pool[k_slot * rec_bytes ..][0..rec_bytes]);
                        decode.quantizeHeadInt8Per32(&tmp_v, D, host_pool[(k_slot + 1) * rec_bytes ..][0..rec_bytes]);
                    }
                }
            }

            try arena.copyIn(device, pool_s, host_pool);
            try arena.copyIn(device, k_st_s, std.mem.sliceAsBytes(k_state_init));
            try arena.copyIn(device, v_st_s, std.mem.sliceAsBytes(v_state_init));

            const kp = abi.Hix2PrefillKvPrepArgs{
                .k_raw_va = k_raw_s.va,
                .v_raw_va = v_raw_s.va,
                .k_state_va = k_st_s.va,
                .v_state_va = v_st_s.va,
                .k_w_va = kcw_s.va,
                .v_w_va = vcw_s.va,
                .dyn_k_va = dyn_k_s.va,
                .dyn_v_va = dyn_v_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .m_tokens = M,
                .num_kv_heads = nkv,
                .head_dim = D,
                .is_dynamic = is_dyn,
                .seq_pos_start = seq_pos_start,
                .window = win,
                .kv_mode = @intFromEnum(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rms_eps = cfg.rms_norm_eps,
            };
            try device.submitKernel(q, k.kv_prep_paged, .{ nkv, M, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null);

            const at = abi.Hix2PrefillAttnArgs{
                .q_raw_va = q_raw_s.va,
                .q_scale_va = qs_s.va,
                .rel_raw_va = rel_raw_s.va,
                .rel_scale_va = rs_s.va,
                .rel_proj_t_va = rp_s.va,
                .sinks_va = sinks_s.va,
                .gate_raw_va = gate_raw_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .out_va = out_s.va,
                .m_tokens = M,
                .seq_pos_start = seq_pos_start,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = D,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = win,
                .kv_mode = @intFromEnum(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                .out_stride = q_ch,
                .pad = 0,
            };
            const ak = if (mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
            try device.submitKernel(q, ak, .{ (M + 15) / 16, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at), sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            try arena.copyOut(device, host_pool, pool_s);
            try arena.copyOut(device, std.mem.sliceAsBytes(gpu_out), out_s);

            try decode.evalRelAttnPagedF64(
                allocator,
                mode,
                q_raw,
                q_scale,
                rel_raw,
                rel_scale,
                rel_proj_t,
                sinks,
                gate_raw,
                blk_tbl,
                host_pool,
                PagerMod.BLOCK_SIZE,
                M,
                seq_pos_start,
                nh,
                nkv,
                D,
                cfg.d_rel,
                cfg.rel_extent,
                win,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                cfg.log_scaling_alpha,
                @floatFromInt(cfg.log_scaling_n_floor),
                ref_out,
            );

            const got_f = try allocator.alloc(f32, M * q_ch);
            defer allocator.free(got_f);
            const ref_f = try allocator.alloc(f32, M * q_ch);
            defer allocator.free(ref_f);
            for (0..M * q_ch) |i| {
                got_f[i] = @floatCast(layer0.f16BitsToF64(gpu_out[i]));
                ref_f[i] = @floatCast(layer0.f16BitsToF64(ref_out[i]));
            }
            const st = layer0.compareF32(got_f, ref_f);
            const tol: f64 = if (mode == .fp16) 5.0e-3 else 1.5e-2;
            if (st.rel_l2 > tol or st.max_abs > 5.0e-2) {
                try out.print("FAIL prefill_attn_tiled (win={d}, {s}): rel_l2={e:.3} max_abs={e:.3}\n", .{
                    win, @tagName(mode), st.rel_l2, st.max_abs,
                });
                return error.VerificationFailed;
            }
            try out.print("[PASS] prefill_attn_tiled (M={d}, win={d}, {s}): rel_l2={e:.3} max_abs={e:.3}\n", .{
                M, win, @tagName(mode), st.rel_l2, st.max_abs,
            });
            try out.flush();

            // Verify Infinity Cache L3 split-KV + combine parity vs BOTH CPU FP64 and single-pass GPU output
            const split_out_s = try arena.alloc(M * q_ch * @sizeOf(u16), 64);
            const split_o_s = try arena.alloc(8 * M * nh * D * @sizeOf(f32), 64);
            const split_m_s = try arena.alloc(8 * M * nh * @sizeOf(f32), 64);
            const split_l_s = try arena.alloc(8 * M * nh * @sizeOf(f32), 64);
            const gpu_split_out = try allocator.alloc(u16, M * q_ch);
            defer allocator.free(gpu_split_out);
            const got_sp_f = try allocator.alloc(f32, M * q_ch);
            defer allocator.free(got_sp_f);

            const split_tests = [_]struct { ns: u32, tps: u32 }{
                .{ .ns = 4, .tps = 5 },
                .{ .ns = 8, .tps = 3 },
            };
            const sk = if (mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
            for (split_tests) |st_cfg| {
                const sp_a = abi.Hix2PrefillAttnSplitArgs{
                    .q_raw_va = q_raw_s.va,
                    .q_scale_va = qs_s.va,
                    .rel_raw_va = rel_raw_s.va,
                    .rel_scale_va = rs_s.va,
                    .rel_proj_t_va = rp_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .kv_pool_va = pool_s.va,
                    .block_table_va = bt_s.va,
                    .out_va = split_out_s.va,
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .m_tokens = M,
                    .seq_pos_start = seq_pos_start,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = D,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = win,
                    .kv_mode = @intFromEnum(mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .num_splits = st_cfg.ns,
                    .tiles_per_split = st_cfg.tps,
                    .pad = 0,
                };
                try device.submitKernel(q, sk, .{ (M + 15) / 16, nkv, st_cfg.ns }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);

                const cb_a = abi.Hix2PrefillAttnCombineArgs{
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .out_va = split_out_s.va,
                    .m_tokens = M,
                    .num_heads = nh,
                    .head_dim = D,
                    .num_splits = st_cfg.ns,
                    .out_stride = q_ch,
                    .pad = 0,
                };
                try device.submitKernel(q, k.attn_l3_combine, .{ M, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_a), sig);
                try device.waitSignal(q, sig, 10_000_000_000);
                try arena.copyOut(device, std.mem.sliceAsBytes(gpu_split_out), split_out_s);
                for (0..M * q_ch) |i| got_sp_f[i] = @floatCast(layer0.f16BitsToF64(gpu_split_out[i]));

                const st_cpu = layer0.compareF32(got_sp_f, ref_f);
                const st_gpu = layer0.compareF32(got_sp_f, got_f);
                if (st_cpu.rel_l2 > tol or st_cpu.max_abs > 5.0e-2 or st_gpu.rel_l2 > 5.0e-4) {
                    try out.print("FAIL prefill_attn_l3_split (win={d}, {s}, splits={d}): vs_cpu rel_l2={e:.3} vs_1pass rel_l2={e:.3}\n", .{
                        win, @tagName(mode), st_cfg.ns, st_cpu.rel_l2, st_gpu.rel_l2,
                    });
                    return error.VerificationFailed;
                }
                try out.print("[PASS] prefill_attn_l3_split (M={d}, win={d}, {s}, splits={d}x{d}): vs_cpu_rel_l2={e:.3} vs_1pass_rel_l2={e:.3}\n", .{
                    M, win, @tagName(mode), st_cfg.ns, st_cfg.tps, st_cpu.rel_l2, st_gpu.rel_l2,
                });
                try out.flush();
            }
        }
    }
}

pub fn runPhase3Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
    phase3_dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
    prefill_len: usize,
    chunk_size: usize,
) !void {
    try testDenseGemm(allocator, device, q, sig, k, mem_kind, out);
    try testHi2PrefillA8(allocator, device, q, sig, k, mem_kind, out);
    try testPrefillAttnTiled(allocator, device, q, sig, k, mem_kind, out);

    const max_len: usize = @max(16512, prefill_len + 128);
    const max_blks: usize = (max_len + 15) / 16 + 4;
    var model = try decode.MegaModel.init(allocator, device, mem_kind, .fp16, max_blks, max_len);
    defer model.deinit();

    var ws = try PrefillWorkspace.init(device, mem_kind, @max(chunk_size, 64), &model);
    defer ws.deinit(device);

    try testPrefillParityAndHandoff(&model, &ws, io, q, sig, k, out, phase3_dump_acc, torch_ref_path);
    try benchPrefillThroughput(&model, &ws, q, sig, k, 1024, chunk_size, out);
    try benchPrefillThroughput(&model, &ws, q, sig, k, 16384, chunk_size, out);
    if (prefill_len != 1024 and prefill_len != 16384) {
        try benchPrefillThroughput(&model, &ws, q, sig, k, prefill_len, chunk_size, out);
    }
}

pub const AttnBenchKernels = struct {
    attn_tiled_fp16: hal.KernelDesc,
    attn_tiled_i8: hal.KernelDesc,
    attn_l3_split_fp16: hal.KernelDesc,
    attn_l3_split_i8: hal.KernelDesc,
    attn_l3_combine: hal.KernelDesc,
};

pub fn benchFlashAttnL3Suite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: AttnBenchKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const M_max: usize = 1024;
    const L_max: usize = 131072;
    const S_max: usize = abi.HIX2_PREFILL_MAX_SPLITS;
    const max_blocks: usize = L_max / PagerMod.BLOCK_SIZE;

    var arena = try ArenaMod.VramArena.init(device, 0, 1024 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const blk_tbl = try allocator.alloc(u32, max_blocks);
    defer allocator.free(blk_tbl);
    for (0..max_blocks) |b| blk_tbl[b] = @intCast((b * 257 + 19) % max_blocks);
    const bt_s = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 64);

    const q_scale = try allocator.alloc(f32, q_ch);
    defer allocator.free(q_scale);
    for (q_scale, 0..) |*d, i| d.* = 1.0 + layer0.detF32(0xA110, i, 1.0 / 512.0);
    const qs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_scale), 64);

    const rel_scale = try allocator.alloc(f32, nh * cfg.d_rel);
    defer allocator.free(rel_scale);
    for (rel_scale, 0..) |*d, i| d.* = 1.0 + layer0.detF32(0xA111, i, 1.0 / 512.0);
    const rs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_scale), 64);

    const rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
    defer allocator.free(rel_proj_t);
    for (rel_proj_t, 0..) |*d, i| d.* = layer0.detF16Bits(0xA112, i, 1.0 / 512.0);
    const rp_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_proj_t), 64);

    const q_raw = try allocator.alloc(u16, M_max * q_ch);
    defer allocator.free(q_raw);
    for (q_raw, 0..) |*d, i| d.* = layer0.detF16Bits(0xA113, i, 1.0 / 64.0);
    const q_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_raw), 64);

    const rel_raw = try allocator.alloc(u16, M_max * nh * cfg.d_rel);
    defer allocator.free(rel_raw);
    for (rel_raw, 0..) |*d, i| d.* = layer0.detF16Bits(0xA114, i, 1.0 / 64.0);
    const rel_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_raw), 64);

    const gate_raw = try allocator.alloc(u16, M_max * q_ch);
    defer allocator.free(gate_raw);
    for (gate_raw, 0..) |*d, i| d.* = layer0.detF16Bits(0xA115, i, 1.0 / 64.0);
    const gate_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_raw), 64);

    const sinks = try allocator.alloc(f32, M_max * nh);
    defer allocator.free(sinks);
    for (sinks, 0..) |*d, i| d.* = layer0.detF32(0xA116, i, 1.0 / 64.0);
    const sinks_s = try arena.allocUpload(device, std.mem.sliceAsBytes(sinks), 64);

    const out_1p_s = try arena.alloc(M_max * q_ch * @sizeOf(u16), 64);
    const out_sp_s = try arena.alloc(M_max * q_ch * @sizeOf(u16), 64);
    const split_o_s = try arena.alloc(S_max * M_max * nh * D * @sizeOf(f32), 64);
    const split_m_s = try arena.alloc(S_max * M_max * nh * @sizeOf(f32), 64);
    const split_l_s = try arena.alloc(S_max * M_max * nh * @sizeOf(f32), 64);

    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };
    const m_list = [_]usize{ 512, 1024 };
    const l_list = [_]usize{ 16384, 32768, 131072 };
    const s_list = [_]u32{ 1, 4, 8, 16, 32 };

    const stage_bytes: usize = 16 * 1024 * 1024;
    const stage_raw = try allocator.alloc(u8, stage_bytes);
    defer allocator.free(stage_raw);
    for (std.mem.bytesAsSlice(u16, stage_raw), 0..) |*d, i| d.* = layer0.detF16Bits(0xA117, i % 4096, 1.0 / 64.0);

    const stage_i8 = try allocator.alloc(u8, 9 * 1024 * 1024);
    defer allocator.free(stage_i8);
    {
        const rec_b = PagerMod.headRecordBytes(.int8_per32, D);
        const hpc: usize = 32;
        var cycle: [hpc * 144]u8 = undefined;
        var tmp_v: [128]f64 = undefined;
        for (0..hpc) |h| {
            for (0..D) |d| tmp_v[d] = layer0.f16BitsToF64(layer0.detF16Bits(0xA117, h * D + d, 1.0 / 64.0));
            decode.quantizeHeadInt8Per32(&tmp_v, D, cycle[h * rec_b ..][0..rec_b]);
        }
        var off: usize = 0;
        while (off < stage_i8.len) {
            const cur = @min(cycle.len, stage_i8.len - off);
            @memcpy(stage_i8[off .. off + cur], cycle[0..cur]);
            off += cur;
        }
    }

    const got_1p = try allocator.alloc(u16, 512 * q_ch);
    defer allocator.free(got_1p);
    const got_sp = try allocator.alloc(u16, 512 * q_ch);
    defer allocator.free(got_sp);
    const f_1p = try allocator.alloc(f32, 512 * q_ch);
    defer allocator.free(f_1p);
    const f_sp = try allocator.alloc(f32, 512 * q_ch);
    defer allocator.free(f_sp);

    for (modes) |mode| {
        const mark_m = arena.mark();
        defer arena.reset(mark_m);

        const rec_bytes = PagerMod.headRecordBytes(mode, D);
        const pool_bytes = max_blocks * PagerMod.BLOCK_SIZE * nkv * 2 * rec_bytes;
        const pool_s = try arena.alloc(pool_bytes, 128);
        const src_chunk = if (mode == .fp16) stage_raw else stage_i8;
        var off: usize = 0;
        while (off < pool_bytes) {
            const cur = @min(src_chunk.len, pool_bytes - off);
            try device.copyH2D(arena.buf, pool_s.offset + off, src_chunk[0..cur]);
            off += cur;
        }

        // Verify S=4,8,16,32 vs S=1 at M=512, L=16384 before timing
        {
            const Mp: u32 = 512;
            const Lp: u32 = 16384;
            const pos_p: u32 = Lp - Mp;
            const at1 = abi.Hix2PrefillAttnArgs{
                .q_raw_va = q_raw_s.va,
                .q_scale_va = qs_s.va,
                .rel_raw_va = rel_raw_s.va,
                .rel_scale_va = rs_s.va,
                .rel_proj_t_va = rp_s.va,
                .sinks_va = sinks_s.va,
                .gate_raw_va = gate_raw_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .out_va = out_1p_s.va,
                .m_tokens = Mp,
                .seq_pos_start = pos_p,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = D,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = 0,
                .kv_mode = @intFromEnum(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                .out_stride = q_ch,
                .pad = 0,
            };
            const ak1 = if (mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
            try device.submitKernel(q, ak1, .{ (Mp + 15) / 16, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at1), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_1p), .{ .va = out_1p_s.va, .offset = out_1p_s.offset, .size = Mp * q_ch * @sizeOf(u16) });
            for (0..Mp * q_ch) |i| f_1p[i] = @floatCast(layer0.f16BitsToF64(got_1p[i]));

            const t1p: u32 = Lp / 64;
            const skp = if (mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
            for ([_]u32{ 4, 8, 16, 32 }) |ns| {
                const tps: u32 = (t1p + ns - 1) / ns;
                const sp_a = abi.Hix2PrefillAttnSplitArgs{
                    .q_raw_va = q_raw_s.va,
                    .q_scale_va = qs_s.va,
                    .rel_raw_va = rel_raw_s.va,
                    .rel_scale_va = rs_s.va,
                    .rel_proj_t_va = rp_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .kv_pool_va = pool_s.va,
                    .block_table_va = bt_s.va,
                    .out_va = out_sp_s.va,
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .m_tokens = Mp,
                    .seq_pos_start = pos_p,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = D,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = 0,
                    .kv_mode = @intFromEnum(mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .num_splits = ns,
                    .tiles_per_split = tps,
                    .pad = 0,
                };
                try device.submitKernel(q, skp, .{ (Mp + 15) / 16, nkv, ns }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                const cb_a = abi.Hix2PrefillAttnCombineArgs{
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .out_va = out_sp_s.va,
                    .m_tokens = Mp,
                    .num_heads = nh,
                    .head_dim = D,
                    .num_splits = ns,
                    .out_stride = q_ch,
                    .pad = 0,
                };
                try device.submitKernel(q, k.attn_l3_combine, .{ Mp, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_a), sig);
                try device.waitSignal(q, sig, 10_000_000_000);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_sp), .{ .va = out_sp_s.va, .offset = out_sp_s.offset, .size = Mp * q_ch * @sizeOf(u16) });
                for (0..Mp * q_ch) |i| f_sp[i] = @floatCast(layer0.f16BitsToF64(got_sp[i]));
                const cmp = layer0.compareF32(f_sp, f_1p);
                if (cmp.rel_l2 > 5.0e-4) {
                    try out.print("FAIL attn_l3_bench parity ({s}, M=512, L=16384, S={d}): vs_1pass rel_l2={e:.3}\n", .{ @tagName(mode), ns, cmp.rel_l2 });
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] attn_l3_bench parity ({s}, M=512, L=16384, S=4/8/16/32 vs S=1): all <= 5.0e-4\n", .{@tagName(mode)});
            try out.flush();
        }

        for (m_list) |M_val| {
            const Mu: u32 = @intCast(M_val);
            const q_tiles: u32 = (Mu + 15) / 16;
            for (l_list) |L_val| {
                const Lu: u32 = @intCast(L_val);
                const pos_start: u32 = Lu - Mu;
                const t1: u32 = Lu / 64;
                const flops: f64 = 4.0 * @as(f64, @floatFromInt(M_val)) * @as(f64, @floatFromInt(nh)) *
                    (@as(f64, @floatFromInt(L_val)) - @as(f64, @floatFromInt(M_val)) * 0.5) * @as(f64, @floatFromInt(D));
                var base_p50_ms: f64 = 0.0;

                for (s_list) |S_val| {
                    const n_warm: usize = 1;
                    const n_it: usize = 5;
                    var times: [n_it]i128 = undefined;
                    var best_ns: i128 = std.math.maxInt(i128);
                    const total_runs = n_warm + n_it;

                    for (0..total_runs) |ri| {
                        const t_start = decode.nowNs();
                        if (S_val == 1) {
                            const at1 = abi.Hix2PrefillAttnArgs{
                                .q_raw_va = q_raw_s.va,
                                .q_scale_va = qs_s.va,
                                .rel_raw_va = rel_raw_s.va,
                                .rel_scale_va = rs_s.va,
                                .rel_proj_t_va = rp_s.va,
                                .sinks_va = sinks_s.va,
                                .gate_raw_va = gate_raw_s.va,
                                .kv_pool_va = pool_s.va,
                                .block_table_va = bt_s.va,
                                .out_va = out_1p_s.va,
                                .m_tokens = Mu,
                                .seq_pos_start = pos_start,
                                .num_heads = nh,
                                .num_kv_heads = nkv,
                                .head_dim = D,
                                .d_rel = cfg.d_rel,
                                .rel_extent = cfg.rel_extent,
                                .window = 0,
                                .kv_mode = @intFromEnum(mode),
                                .block_size = PagerMod.BLOCK_SIZE,
                                .qk_clip = cfg.qk_l2_clip_threshold,
                                .rel_clip = cfg.rel_l2_clip_threshold,
                                .log_alpha = cfg.log_scaling_alpha,
                                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                                .out_stride = q_ch,
                                .pad = 0,
                            };
                            const ak = if (mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
                            try device.submitKernel(q, ak, .{ q_tiles, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at1), sig);
                        } else {
                            const tps: u32 = (t1 + S_val - 1) / S_val;
                            const sp_a = abi.Hix2PrefillAttnSplitArgs{
                                .q_raw_va = q_raw_s.va,
                                .q_scale_va = qs_s.va,
                                .rel_raw_va = rel_raw_s.va,
                                .rel_scale_va = rs_s.va,
                                .rel_proj_t_va = rp_s.va,
                                .sinks_va = sinks_s.va,
                                .gate_raw_va = gate_raw_s.va,
                                .kv_pool_va = pool_s.va,
                                .block_table_va = bt_s.va,
                                .out_va = out_sp_s.va,
                                .split_o_va = split_o_s.va,
                                .split_m_va = split_m_s.va,
                                .split_l_va = split_l_s.va,
                                .m_tokens = Mu,
                                .seq_pos_start = pos_start,
                                .num_heads = nh,
                                .num_kv_heads = nkv,
                                .head_dim = D,
                                .d_rel = cfg.d_rel,
                                .rel_extent = cfg.rel_extent,
                                .window = 0,
                                .kv_mode = @intFromEnum(mode),
                                .block_size = PagerMod.BLOCK_SIZE,
                                .qk_clip = cfg.qk_l2_clip_threshold,
                                .rel_clip = cfg.rel_l2_clip_threshold,
                                .log_alpha = cfg.log_scaling_alpha,
                                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                                .out_stride = q_ch,
                                .num_splits = S_val,
                                .tiles_per_split = tps,
                                .pad = 0,
                            };
                            const sk = if (mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
                            try device.submitKernel(q, sk, .{ q_tiles, nkv, S_val }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                            const cb_a = abi.Hix2PrefillAttnCombineArgs{
                                .split_o_va = split_o_s.va,
                                .split_m_va = split_m_s.va,
                                .split_l_va = split_l_s.va,
                                .sinks_va = sinks_s.va,
                                .gate_raw_va = gate_raw_s.va,
                                .out_va = out_sp_s.va,
                                .m_tokens = Mu,
                                .num_heads = nh,
                                .head_dim = D,
                                .num_splits = S_val,
                                .out_stride = q_ch,
                                .pad = 0,
                            };
                            try device.submitKernel(q, k.attn_l3_combine, .{ Mu, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_a), sig);
                        }
                        try device.waitSignal(q, sig, 10_000_000_000);
                        const dt = decode.nowNs() - t_start;
                        if (ri >= n_warm) {
                            const idx_it = ri - n_warm;
                            times[idx_it] = dt;
                            if (dt < best_ns) best_ns = dt;
                        }
                    }

                    std.mem.sort(i128, &times, {}, std.sort.asc(i128));
                    const min_ms = @as(f64, @floatFromInt(best_ns)) / 1.0e6;
                    const p50_ms = @as(f64, @floatFromInt(times[n_it / 2])) / 1.0e6;
                    if (S_val == 1) base_p50_ms = p50_ms;
                    const tflops = flops / (p50_ms * 1.0e9);
                    const speedup = base_p50_ms / p50_ms;
                    try out.print("[ATTN_L3_BENCH] mode={s} M={d} L={d} splits={d} min_ms={d:.3} p50_ms={d:.3} tflops={d:.2} speedup={d:.2}x\n", .{
                        @tagName(mode), M_val, L_val, S_val, min_ms, p50_ms, tflops, speedup,
                    });
                    try out.flush();
                }
            }
        }
    }
}


test "computePrefillL3Splits CU scaling" {
    try std.testing.expectEqual(@as(u32, 1), computePrefillL3Splits(65536, 256, 512, 8, 96).num_splits);
    try std.testing.expectEqual(@as(u32, 1), computePrefillL3Splits(0, 1024, 0, 8, 96).num_splits);

    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(16384, 256, 0, 8, 60).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(16384, 256, 0, 8, 72).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(16384, 256, 0, 8, 96).num_splits);

    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(131072, 16, 0, 8, 60).num_splits);
    try std.testing.expectEqual(@as(u32, 9), computePrefillL3Splits(131072, 16, 0, 8, 72).num_splits);
    try std.testing.expectEqual(@as(u32, 12), computePrefillL3Splits(131072, 16, 0, 8, 96).num_splits);

    try std.testing.expectEqual(@as(u32, 24), computePrefillL3Splits(131072, 16, 0, 4, 96).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(4096, 16, 0, 8, 96).num_splits);
    try std.testing.expectEqual(abi.HIX2_PREFILL_MAX_SPLITS, computePrefillL3Splits(131072, 16, 0, 2, 96).num_splits);
}
