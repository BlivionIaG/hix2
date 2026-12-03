const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const ArenaMod = @import("../mem/arena.zig");
const PagerMod = @import("../mem/kv_conv_pager.zig");
const cfg = @import("inkling2_config.zig").Inkling2Config;
const layer0 = @import("inkling2_layer0.zig");
const decode = @import("inkling2_decode.zig");
const prefill = @import("inkling2_prefill.zig");

const SEED_BASE: u64 = decode.SEED_BASE;
const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const SOFTCAP: f32 = decode.SOFTCAP;
const NUM_TAPS: usize = decode.NUM_TAPS;

pub const BLOCK: usize = abi.HIX2_DSPARK_BLOCK; // 8
pub const LAYERS: usize = abi.HIX2_DSPARK_LAYERS; // 3
pub const RANK: usize = abi.HIX2_DSPARK_MARKOV_RANK; // 256
pub const KV_BLOCK_SIZE: usize = abi.HIX2_DSPARK_KV_BLOCK_SIZE; // 16

comptime {
    if (@sizeOf(abi.Hix2DsparkMixRmsArgs) != 56) @compileError("Hix2DsparkMixRmsArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkEmbedBlockArgs) != 80) @compileError("Hix2DsparkEmbedBlockArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkAddRmsNormArgs) != 48) @compileError("Hix2DsparkAddRmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkSiluMulArgs) != 24) @compileError("Hix2DsparkSiluMulArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkLinearArgs) != 56) @compileError("Hix2DsparkLinearArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkQkvPrepArgs) != 88) @compileError("Hix2DsparkQkvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkAttnSplitArgs) != 96) @compileError("Hix2DsparkAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkAttnCombineArgs) != 56) @compileError("Hix2DsparkAttnCombineArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkMarkovStepArgs) != 88) @compileError("Hix2DsparkMarkovStepArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkHeadLogitsArgs) != 72) @compileError("Hix2DsparkHeadLogitsArgs size mismatch");
    if (@sizeOf(abi.Hix2DsparkArgmaxArgs) != 40) @compileError("Hix2DsparkArgmaxArgs size mismatch");
}

pub const DsparkKernels = struct {
    mix_rms: hal.KernelDesc,
    embed_block: hal.KernelDesc,
    add_rmsnorm: hal.KernelDesc,
    silu_mul: hal.KernelDesc,
    linear: hal.KernelDesc,
    qkv_prep: hal.KernelDesc,
    attn_split: hal.KernelDesc,
    attn_combine: hal.KernelDesc,
    markov_step: hal.KernelDesc,
    head_logits: hal.KernelDesc,
    argmax: hal.KernelDesc,
};

pub const DsparkModelConfig = struct {
    hidden_size: u32 = cfg.hidden_size,
    intermediate_size: u32 = abi.HIX2_DSPARK_INTER,
    num_heads: u32 = cfg.num_attention_heads,
    num_kv_heads: u32 = cfg.num_key_value_heads,
    head_dim: u32 = cfg.head_dim,
    num_layers: u32 = LAYERS,
    sliding_window: u32 = cfg.sliding_window_size,
    markov_rank: u32 = RANK,
    vocab_rows: u32 = VOCAB_SIZE,
    softcap: f32 = SOFTCAP,
    rms_eps: f32 = cfg.rms_norm_eps,
    rope_theta: f64 = 1_000_000.0,
    max_seq_len: usize = 16_512,
    max_reqs: usize = 2,
};

// ---------------------------------------------------------------------------
// Pure-Zig NumPy .npy (v1/v2, 1D <i4) parser
// ---------------------------------------------------------------------------

pub fn parseNpyInt32Bytes(allocator: std.mem.Allocator, raw: []const u8) ![]u32 {
    if (raw.len < 12) return error.InvalidFormat;
    if (!std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidFormat;
    const major = raw[6];
    const hdr_off: usize = if (major == 1) 10 else if (major == 2) 12 else return error.InvalidFormat;
    if (raw.len < hdr_off) return error.InvalidFormat;
    const hdr_len: usize = if (major == 1)
        std.mem.readInt(u16, raw[8..10], .little)
    else
        std.mem.readInt(u32, raw[8..12], .little);
    const data_off = hdr_off + hdr_len;
    if (data_off > raw.len) return error.InvalidFormat;
    const hdr = raw[hdr_off..data_off];
    const is_i4 = std.mem.indexOf(u8, hdr, "'<i4'") != null or std.mem.indexOf(u8, hdr, "\"<i4\"") != null or
        std.mem.indexOf(u8, hdr, "'i4'") != null or std.mem.indexOf(u8, hdr, "'<u4'") != null or
        std.mem.indexOf(u8, hdr, "\"<u4\"") != null;
    const is_i8 = std.mem.indexOf(u8, hdr, "'<i8'") != null or std.mem.indexOf(u8, hdr, "\"<i8\"") != null or
        std.mem.indexOf(u8, hdr, "'i8'") != null or std.mem.indexOf(u8, hdr, "'<u8'") != null or
        std.mem.indexOf(u8, hdr, "\"<u8\"") != null;
    if (!is_i4 and !is_i8) return error.UnsupportedDtype;

    const shape_kw = std.mem.indexOf(u8, hdr, "'shape':") orelse std.mem.indexOf(u8, hdr, "\"shape\":") orelse return error.InvalidFormat;
    const paren_l = std.mem.indexOfScalarPos(u8, hdr, shape_kw, '(') orelse return error.InvalidFormat;
    const paren_r = std.mem.indexOfScalarPos(u8, hdr, paren_l, ')') orelse return error.InvalidFormat;
    const shape_inner = std.mem.trim(u8, hdr[paren_l + 1 .. paren_r], " ,");
    const n_elems = try std.fmt.parseInt(usize, shape_inner, 10);
    const elem_bytes: usize = if (is_i8) 8 else 4;
    if (data_off + n_elems * elem_bytes > raw.len) return error.UnexpectedEof;

    const out = try allocator.alloc(u32, n_elems);
    errdefer allocator.free(out);
    for (0..n_elems) |i| {
        if (is_i8) {
            const v = std.mem.readInt(i64, raw[data_off + i * 8 ..][0..8], .little);
            if (v < 0 or v > std.math.maxInt(u32)) return error.InvalidTokenId;
            out[i] = @intCast(v);
        } else {
            const v = std.mem.readInt(i32, raw[data_off + i * 4 ..][0..4], .little);
            if (v < 0) return error.InvalidTokenId;
            out[i] = @intCast(v);
        }
    }
    return out;
}

pub fn loadNpyInt32File(allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]u32 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(raw);
    return parseNpyInt32Bytes(allocator, raw);
}

// ---------------------------------------------------------------------------
// 100% Lossless Leviathan / Chen Verification & Adaptive K Schedule
// ---------------------------------------------------------------------------

pub fn argmaxF32(logits: []const f32) u32 {
    var best_v: f32 = -std.math.inf(f32);
    var best_i: u32 = 0;
    for (logits, 0..) |v, idx| {
        if (!std.math.isNan(v) and v > best_v) {
            best_v = v;
            best_i = @intCast(idx);
        }
    }
    return best_i;
}

pub fn verifyGreedy(
    draft_tokens: []const u32,
    target_logits_rows: []const f32,
    vocab_size: usize,
) struct { n_accepted: usize, bonus_or_fix_tok: u32 } {
    const k = draft_tokens.len;
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    for (0..k) |i| {
        const pred = argmaxF32(target_logits_rows[i * vocab_size ..][0..vocab_size]);
        if (pred != draft_tokens[i]) {
            return .{ .n_accepted = i, .bonus_or_fix_tok = pred };
        }
    }
    const bonus = argmaxF32(target_logits_rows[k * vocab_size ..][0..vocab_size]);
    return .{ .n_accepted = k, .bonus_or_fix_tok = bonus };
}

fn nextRandU01(state: *u64) f64 {
    var x = state.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state.* = x;
    const r53: u64 = (x *% 0x2545F4914F6CDD1D) >> 11;
    return @as(f64, @floatFromInt(r53)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
}

fn softmaxTempF64(logits: []const f32, temp: f64, probs: []f64) void {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const fv: f64 = if (std.math.isNan(v)) -1.0e30 else @as(f64, v) / temp;
        if (fv > mx) mx = fv;
    }
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const fv: f64 = if (std.math.isNan(v)) -1.0e30 else @as(f64, v) / temp;
        const e = @exp(fv - mx);
        probs[i] = e;
        sum += e;
    }
    const inv = if (sum > 0.0) 1.0 / sum else 0.0;
    for (probs) |*p| p.* *= inv;
}

fn sampleCategorical(probs: []const f64, rng_state: *u64) u32 {
    const u = nextRandU01(rng_state);
    var cum: f64 = 0.0;
    for (probs, 0..) |p, i| {
        cum += p;
        if (u < cum) return @intCast(i);
    }
    return @intCast(probs.len - 1);
}

fn applyTopKTopP(probs: []f64, top_k: u32, top_p: f64, tmp_idx: []usize) void {
    const V = probs.len;
    if ((top_k == 0 or top_k >= V) and top_p >= 1.0) return;

    const k_lim: usize = if (top_k > 0 and top_k < V) @intCast(top_k) else V;
    for (0..V) |i| tmp_idx[i] = i;

    if (top_p < 1.0 or k_lim < V) {
        // Partial selection if top_k is small and top_p == 1.0, else sort indices descending by prob
        if (top_p >= 1.0 and k_lim <= 128) {
            for (0..k_lim) |i| {
                var best = i;
                var best_p = probs[tmp_idx[i]];
                for (i + 1..V) |j| {
                    const pj = probs[tmp_idx[j]];
                    if (pj > best_p) {
                        best_p = pj;
                        best = j;
                    }
                }
                const sw = tmp_idx[i];
                tmp_idx[i] = tmp_idx[best];
                tmp_idx[best] = sw;
            }
        } else {
            const Ctx = struct { p: []const f64 };
            std.mem.sort(usize, tmp_idx, Ctx{ .p = probs }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    return ctx.p[a] > ctx.p[b];
                }
            }.lessThan);
        }
    }

    var keep: usize = 0;
    var cum: f64 = 0.0;
    while (keep < k_lim) {
        cum += probs[tmp_idx[keep]];
        keep += 1;
        if (top_p < 1.0 and cum >= top_p) break;
    }
    if (keep == 0) keep = 1;

    for (keep..V) |i| probs[tmp_idx[i]] = 0.0;
    var sum: f64 = 0.0;
    for (0..keep) |i| sum += probs[tmp_idx[i]];
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (0..keep) |i| probs[tmp_idx[i]] *= inv;
    }
}

pub fn verifyStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_rows: []const f32,
    target_logits_rows: []const f32,
    vocab_size: usize,
    temp: f64,
    rng_state: *u64,
) !struct { n_accepted: usize, bonus_or_fix_tok: u32 } {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_rows.len == k * vocab_size);
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    const p = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p);
    const q = try allocator.alloc(f64, vocab_size);
    defer allocator.free(q);

    for (0..k) |i| {
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        softmaxTempF64(draft_logits_rows[i * vocab_size ..][0..vocab_size], temp, q);
        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const d = @max(0.0, p[v] - q[v]);
            p[v] = d;
            res_sum += d;
        }
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (p) |*pv_ref| pv_ref.* *= inv;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }
    softmaxTempF64(target_logits_rows[k * vocab_size ..][0..vocab_size], temp, p);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification with hot-vocab draft expansion,
/// target softcap alignment, and exact top-k/top-p target filtering.
pub fn verifyStochasticFiltered(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !struct { n_accepted: usize, bonus_or_fix_tok: u32 } {
    const k = draft_tokens.len;
    const d_vocab = if (hot_ids) |h| h.len else vocab_size;
    std.debug.assert(draft_logits_f16.len == k * d_vocab);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    const p = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p);
    const q = try allocator.alloc(f64, vocab_size);
    defer allocator.free(q);
    const t_row = try allocator.alloc(f32, vocab_size);
    defer allocator.free(t_row);
    const d_row = try allocator.alloc(f32, vocab_size);
    defer allocator.free(d_row);
    const tmp_idx = try allocator.alloc(usize, vocab_size);
    defer allocator.free(tmp_idx);

    const fillTargetRow = struct {
        fn go(raw_row: []const f32, out_sc: []f32, sc: f32) void {
            if (sc > 0.0) {
                const sc_d: f64 = @floatCast(sc);
                for (raw_row, 0..) |rv, vi| {
                    out_sc[vi] = @floatCast(sc_d * std.math.tanh(@as(f64, rv) / sc_d));
                }
            } else {
                @memcpy(out_sc, raw_row);
            }
        }
    }.go;

    for (0..k) |i| {
        fillTargetRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        const src_d = draft_logits_f16[i * d_vocab ..][0..d_vocab];
        if (hot_ids) |hids| {
            @memset(d_row, -1.0e30);
            for (hids, 0..) |gid, li| {
                d_row[gid] = @floatCast(@as(f16, @bitCast(src_d[li])));
            }
        } else {
            for (src_d, 0..) |hv, vi| {
                d_row[vi] = @floatCast(@as(f16, @bitCast(hv)));
            }
        }
        softmaxTempF64(d_row, temp, q);
        applyTopKTopP(q, top_k, top_p, tmp_idx);

        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const d = @max(0.0, p[v] - q[v]);
            tmp_idx[0] = v;
            res_sum += d;
        }
        if (res_sum > 0.0) {
            for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        fillTargetRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillTargetRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

pub const AdaptiveDsparkSchedule = struct {
    max_draft: u32 = 7,
    ema_accept: f64 = 0.72,
    decay: f64 = 0.85,

    pub fn selectK(self: *const AdaptiveDsparkSchedule, batch_size: u32) u32 {
        if (batch_size == 0 or batch_size >= 4) return 0;
        if (batch_size == 3) return if (self.ema_accept >= 0.75) @min(self.max_draft, 2) else 0;
        if (batch_size == 2) {
            if (self.ema_accept >= 0.65) return @min(self.max_draft, 3);
            if (self.ema_accept >= 0.45) return @min(self.max_draft, 2);
            return 0;
        }
        if (self.ema_accept >= 0.82) return @min(self.max_draft, 7);
        if (self.ema_accept >= 0.68) return @min(self.max_draft, 5);
        if (self.ema_accept >= 0.52) return @min(self.max_draft, 4);
        if (self.ema_accept >= 0.35) return @min(self.max_draft, 2);
        return 0;
    }

    pub fn observe(self: *AdaptiveDsparkSchedule, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const rate = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted));
        self.ema_accept = self.decay * self.ema_accept + (1.0 - self.decay) * rate;
    }
};

// ---------------------------------------------------------------------------
// Deterministic Seed Helpers & Draft Model / Workspace
// ---------------------------------------------------------------------------

fn f16FromVal(v: f64) u16 {
    return @bitCast(@as(u16, @bitCast(@as(f16, @floatCast(v)))));
}

fn fillDetF16(buf: []u16, seed: u64, scale: f64) void {
    for (buf, 0..) |*dst, i| {
        const s = seed +% @as(u64, @intCast(i)) *% 0x9E3779B97F4A7C15;
        const m = @as(i64, @intCast((s >> 40) & 0x3FF)) - 512;
        dst.* = @bitCast(@as(f16, @floatCast(@as(f64, @floatFromInt(m)) * (scale / 512.0))));
    }
}

fn fillDetPosF16(buf: []u16, seed: u64, base: f64, span: f64) void {
    for (buf, 0..) |*dst, i| {
        const s = seed +% @as(u64, @intCast(i)) *% 0xBF58476D1CE4E5B9;
        const u = @as(f64, @floatFromInt((s >> 40) & 0x3FF)) / 1024.0;
        dst.* = @bitCast(@as(f16, @floatCast(base + u * span)));
    }
}

fn fillDetF32(buf: []f32, seed: u64, scale: f64) void {
    for (buf, 0..) |*dst, i| {
        const s = seed +% @as(u64, @intCast(i)) *% 0x9E3779B97F4A7C15;
        const m = @as(i64, @intCast((s >> 40) & 0x3FF)) - 512;
        dst.* = @floatCast(@as(f64, @floatFromInt(m)) * (scale / 512.0));
    }
}

const DraftLayerHost = struct {
    input_ln_w: []u16,
    post_ln_w: []u16,
    qkv_w: []u16,
    kvctx_w: []u16,
    o_w: []u16,
    q_norm_w: []u16,
    k_norm_w: []u16,
    kctx_norm_w: []u16,
    gate_up_w: []u16,
    down_w: []u16,
};

const DraftLayerVas = struct {
    input_ln_w_va: u64,
    post_ln_w_va: u64,
    qkv_w_va: u64,
    kvctx_w_va: u64,
    o_w_va: u64,
    q_norm_w_va: u64,
    k_norm_w_va: u64,
    kctx_norm_w_va: u64,
    gate_up_w_va: u64,
    down_w_va: u64,
    kv_cache_va: u64,
    block_table_va: u64,
    max_l_blocks: u32,
    window: u32,
};

pub const DsparkModel = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg_m: DsparkModelConfig,
    arena: ArenaMod.VramArena,

    // Host copies (used by CPU FP64 oracle and host helpers)
    fuse_weight: []f32, // [4, 4]
    dflare_backbone_w: []u16, // [3, H]
    dflare_markov_w: []u16, // [H]
    mask_embed: []u16, // [H]
    norm_w: []u16, // [H]
    inv_freq: []f64, // [D/2]
    w1: []u16, // [vocab_rows, R]
    rnn_wt: []u16, // [2*R, 3*R]
    rnn_wh: []u16, // [3*R, H]
    rnn_wf: []u16, // [3*R, H]
    rnn_bias: []f32, // [3*R]
    fold_w: []u16, // [vocab_rows, R]
    fold_b: []f32, // [vocab_rows]
    embed_table_host: []u16, // borrowed or owned
    embed_norm_w_host: []f32, // borrowed or owned
    lm_head_w_host: []u16, // borrowed or owned
    owns_shared_target: bool,
    has_host_weights: bool = true,
    layers: [LAYERS]DraftLayerHost,
    block_tables: [LAYERS][]u32,

    // Device slices
    fuse_weight_va: u64,
    dflare_backbone_w_va: u64,
    dflare_markov_w_va: u64,
    mask_embed_va: u64,
    norm_w_va: u64,
    inv_freq_va: u64,
    w1_va: u64,
    rnn_wt_va: u64,
    rnn_wh_va: u64,
    rnn_wf_va: u64,
    rnn_bias_va: u64,
    fold_w_va: u64,
    fold_b_va: u64,
    embed_table_va: u64,
    embed_norm_w_va: u64,
    lm_head_w_va: u64,
    lm_head_compacted: bool = false,
    layer_vas: [LAYERS]DraftLayerVas,

    // Optional hot-vocab remap table
    hot_vocab_len: u32 = 0,
    hot_ids_va: u64 = 0,
    hot_fold_w_va: u64 = 0,
    hot_fold_b_va: u64 = 0,
    hot_ids_host: ?[]u32 = null,
    hot_ids_s: ?ArenaMod.VramSlice = null,
    hot_fold_w_s: ?ArenaMod.VramSlice = null,
    hot_fold_b_s: ?ArenaMod.VramSlice = null,

    // Context KV + scratch slices
    layer_slices: [LAYERS]struct { kv: ArenaMod.VramSlice, bt: ArenaMod.VramSlice },
    ctx_taps_s: ArenaMod.VramSlice,
    ctx_mix_s: ArenaMod.VramSlice,
    ctx_kv_s: ArenaMod.VramSlice,
    ctx_pos_s: ArenaMod.VramSlice,
    ctx_slot_s: ArenaMod.VramSlice,
    block_ids_s: ArenaMod.VramSlice,
    block_pos_s: ArenaMod.VramSlice,
    block_slots_s: ArenaMod.VramSlice,
    seq_lens_s: ArenaMod.VramSlice,
    resid_s: ArenaMod.VramSlice,
    xn_s: ArenaMod.VramSlice,
    qkv_s: ArenaMod.VramSlice,
    q_s: ArenaMod.VramSlice,
    attn_out_s: ArenaMod.VramSlice,
    delta_s: ArenaMod.VramSlice,
    gu_s: ArenaMod.VramSlice,
    act_s: ArenaMod.VramSlice,
    backbone_out_s: ArenaMod.VramSlice,
    part_m_s: ArenaMod.VramSlice,
    part_l_s: ArenaMod.VramSlice,
    part_o_s: ArenaMod.VramSlice,
    f_rnn_s: ArenaMod.VramSlice,
    ctx_h_s: ArenaMod.VramSlice,
    ctx_f_s: ArenaMod.VramSlice,
    markov_state_s: ArenaMod.VramSlice,
    latent_s: ArenaMod.VramSlice,
    base_logits_s: ArenaMod.VramSlice,
    step_logits_s: ArenaMod.VramSlice,
    prev_tok_s: ArenaMod.VramSlice,
    out_tok_s: ArenaMod.VramSlice,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        m_cfg: DsparkModelConfig,
        shared_target: ?struct {
            embed_table: []u16,
            embed_norm_w: []f32,
            lm_head_w: []u16,
            embed_table_va: u64,
            embed_norm_w_va: u64,
            lm_head_w_va: u64,
        },
        arena_mb: usize,
    ) !DsparkModel {
        const H = m_cfg.hidden_size;
        const inter = m_cfg.intermediate_size;
        const nh = m_cfg.num_heads;
        const nkv = m_cfg.num_kv_heads;
        const D = m_cfg.head_dim;
        const R = m_cfg.markov_rank;
        const V = m_cfg.vocab_rows;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const max_ctx_chunk: usize = 64;
        const max_rows: usize = m_cfg.max_reqs * BLOCK;
        const max_splits: usize = 128;

        var arena = try ArenaMod.VramArena.init(device, 0, arena_mb * 1024 * 1024, kind);
        errdefer arena.deinit(device);

        var self = DsparkModel{
            .allocator = allocator,
            .device = device,
            .cfg_m = m_cfg,
            .arena = arena,
            .fuse_weight = try allocator.alloc(f32, (LAYERS + 1) * 4),
            .dflare_backbone_w = try allocator.alloc(u16, LAYERS * H),
            .dflare_markov_w = try allocator.alloc(u16, H),
            .mask_embed = try allocator.alloc(u16, H),
            .norm_w = try allocator.alloc(u16, H),
            .inv_freq = try allocator.alloc(f64, D / 2),
            .w1 = try allocator.alloc(u16, V * R),
            .rnn_wt = try allocator.alloc(u16, 2 * R * 3 * R),
            .rnn_wh = try allocator.alloc(u16, 3 * R * H),
            .rnn_wf = try allocator.alloc(u16, 3 * R * H),
            .rnn_bias = try allocator.alloc(f32, 3 * R),
            .fold_w = try allocator.alloc(u16, V * R),
            .fold_b = try allocator.alloc(f32, V),
            .embed_table_host = undefined,
            .embed_norm_w_host = undefined,
            .lm_head_w_host = undefined,
            .owns_shared_target = shared_target == null,
            .layers = undefined,
            .block_tables = undefined,
            .fuse_weight_va = 0,
            .dflare_backbone_w_va = 0,
            .dflare_markov_w_va = 0,
            .mask_embed_va = 0,
            .norm_w_va = 0,
            .inv_freq_va = 0,
            .w1_va = 0,
            .rnn_wt_va = 0,
            .rnn_wh_va = 0,
            .rnn_wf_va = 0,
            .rnn_bias_va = 0,
            .fold_w_va = 0,
            .fold_b_va = 0,
            .embed_table_va = 0,
            .embed_norm_w_va = 0,
            .lm_head_w_va = 0,
            .layer_vas = undefined,
            .layer_slices = undefined,
            .ctx_taps_s = undefined,
            .ctx_mix_s = undefined,
            .ctx_kv_s = undefined,
            .ctx_pos_s = undefined,
            .ctx_slot_s = undefined,
            .block_ids_s = undefined,
            .block_pos_s = undefined,
            .block_slots_s = undefined,
            .seq_lens_s = undefined,
            .resid_s = undefined,
            .xn_s = undefined,
            .qkv_s = undefined,
            .q_s = undefined,
            .attn_out_s = undefined,
            .delta_s = undefined,
            .gu_s = undefined,
            .act_s = undefined,
            .backbone_out_s = undefined,
            .part_m_s = undefined,
            .part_l_s = undefined,
            .part_o_s = undefined,
            .f_rnn_s = undefined,
            .ctx_h_s = undefined,
            .ctx_f_s = undefined,
            .markov_state_s = undefined,
            .latent_s = undefined,
            .base_logits_s = undefined,
            .step_logits_s = undefined,
            .prev_tok_s = undefined,
            .out_tok_s = undefined,
        };

        fillDetF32(self.fuse_weight, SEED_BASE + 9001, 0.4);
        fillDetPosF16(self.dflare_backbone_w, SEED_BASE + 9002, 0.85, 0.30);
        fillDetPosF16(self.dflare_markov_w, SEED_BASE + 9003, 0.85, 0.30);
        fillDetF16(self.mask_embed, SEED_BASE + 9004, 0.20);
        fillDetPosF16(self.norm_w, SEED_BASE + 9005, 0.90, 0.20);
        for (0..(D / 2)) |i| {
            const exp_val = -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(D));
            self.inv_freq[i] = std.math.pow(f64, m_cfg.rope_theta, exp_val);
        }
        fillDetF16(self.w1, SEED_BASE + 9006, 0.12);
        fillDetF16(self.rnn_wt, SEED_BASE + 9007, 0.08);
        fillDetF16(self.rnn_wh, SEED_BASE + 9008, 0.06);
        fillDetF16(self.rnn_wf, SEED_BASE + 9009, 0.06);
        fillDetF32(self.rnn_bias, SEED_BASE + 9010, 0.10);
        fillDetF16(self.fold_w, SEED_BASE + 9011, 0.09);
        fillDetF32(self.fold_b, SEED_BASE + 9012, 0.05);

        const upload = struct {
            fn slice(ar: *ArenaMod.VramArena, dev: hal.DeviceHAL, bytes: []const u8) !u64 {
                const s = try ar.alloc(bytes.len, 64);
                try ar.copyIn(dev, s, bytes);
                return s.va;
            }
        }.slice;

        self.fuse_weight_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.fuse_weight));
        self.dflare_backbone_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.dflare_backbone_w));
        self.dflare_markov_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.dflare_markov_w));
        self.mask_embed_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.mask_embed));
        self.norm_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.norm_w));
        self.inv_freq_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.inv_freq));
        self.w1_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.w1));
        self.rnn_wt_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.rnn_wt));
        self.rnn_wh_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.rnn_wh));
        self.rnn_wf_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.rnn_wf));
        self.rnn_bias_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.rnn_bias));
        self.fold_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.fold_w));
        self.fold_b_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.fold_b));

        if (shared_target) |st| {
            self.embed_table_host = st.embed_table;
            self.embed_norm_w_host = st.embed_norm_w;
            self.lm_head_w_host = st.lm_head_w;
            self.embed_table_va = st.embed_table_va;
            self.embed_norm_w_va = st.embed_norm_w_va;
            self.lm_head_w_va = st.lm_head_w_va;
        } else {
            self.embed_table_host = try allocator.alloc(u16, V * H);
            self.embed_norm_w_host = try allocator.alloc(f32, H);
            self.lm_head_w_host = try allocator.alloc(u16, V * H);
            fillDetF16(self.embed_table_host, SEED_BASE + 9013, 0.25);
            for (self.embed_norm_w_host, 0..) |*w, i| {
                w.* = @floatCast(0.9 + @as(f64, @floatFromInt(i % 13)) * 0.015);
            }
            fillDetF16(self.lm_head_w_host, SEED_BASE + 9014, 0.08);
            self.embed_table_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.embed_table_host));
            self.embed_norm_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.embed_norm_w_host));
            self.lm_head_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(self.lm_head_w_host));
        }

        for (0..LAYERS) |li| {
            const win: u32 = if (li < 2) m_cfg.sliding_window else 0;
            const max_span: usize = if (win > 0) (win + BLOCK + 32) else (m_cfg.max_seq_len + BLOCK + 32);
            const max_l_blks: usize = (max_span + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            const n_phys: usize = m_cfg.max_reqs * max_l_blks;
            const blk_bytes: usize = @as(usize, nkv) * 2 * KV_BLOCK_SIZE * D * @sizeOf(u16);

            const l_seed = SEED_BASE + 9100 + @as(u64, li) * 32;
            self.layers[li] = .{
                .input_ln_w = try allocator.alloc(u16, H),
                .post_ln_w = try allocator.alloc(u16, H),
                .qkv_w = try allocator.alloc(u16, (q_ch + 2 * kv_ch) * H),
                .kvctx_w = try allocator.alloc(u16, (2 * kv_ch) * H),
                .o_w = try allocator.alloc(u16, H * q_ch),
                .q_norm_w = try allocator.alloc(u16, D),
                .k_norm_w = try allocator.alloc(u16, D),
                .kctx_norm_w = try allocator.alloc(u16, D),
                .gate_up_w = try allocator.alloc(u16, (2 * inter) * H),
                .down_w = try allocator.alloc(u16, H * inter),
            };
            const L = &self.layers[li];
            fillDetPosF16(L.input_ln_w, l_seed + 1, 0.85, 0.30);
            fillDetPosF16(L.post_ln_w, l_seed + 2, 0.85, 0.30);
            fillDetF16(L.qkv_w, l_seed + 3, 0.04);
            fillDetF16(L.kvctx_w, l_seed + 4, 0.04);
            fillDetF16(L.o_w, l_seed + 5, 0.04);
            fillDetPosF16(L.q_norm_w, l_seed + 6, 0.85, 0.30);
            fillDetPosF16(L.k_norm_w, l_seed + 7, 0.85, 0.30);
            fillDetPosF16(L.kctx_norm_w, l_seed + 8, 0.85, 0.30);
            fillDetF16(L.gate_up_w, l_seed + 9, 0.04);
            fillDetF16(L.down_w, l_seed + 10, 0.03);

            self.block_tables[li] = try allocator.alloc(u32, m_cfg.max_reqs * max_l_blks);
            for (0..m_cfg.max_reqs) |r| {
                for (0..max_l_blks) |lb| {
                    self.block_tables[li][r * max_l_blks + lb] = @intCast(r * max_l_blks + lb);
                }
            }

            const kv_s = try self.arena.alloc(n_phys * blk_bytes, 128);
            const bt_s = try self.arena.alloc(m_cfg.max_reqs * max_l_blks * @sizeOf(u32), 64);
            try self.arena.copyIn(device, bt_s, std.mem.sliceAsBytes(self.block_tables[li]));
            self.layer_slices[li] = .{ .kv = kv_s, .bt = bt_s };

            self.layer_vas[li] = .{
                .input_ln_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.input_ln_w)),
                .post_ln_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.post_ln_w)),
                .qkv_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.qkv_w)),
                .kvctx_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.kvctx_w)),
                .o_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.o_w)),
                .q_norm_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.q_norm_w)),
                .k_norm_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.k_norm_w)),
                .kctx_norm_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.kctx_norm_w)),
                .gate_up_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.gate_up_w)),
                .down_w_va = try upload(&self.arena, device, std.mem.sliceAsBytes(L.down_w)),
                .kv_cache_va = kv_s.va,
                .block_table_va = bt_s.va,
                .max_l_blocks = @intCast(max_l_blks),
                .window = win,
            };
        }

        // Workspace slices
        self.ctx_taps_s = try self.arena.alloc(max_ctx_chunk * NUM_TAPS * H * @sizeOf(u16), 64);
        self.ctx_mix_s = try self.arena.alloc(LAYERS * max_ctx_chunk * H * @sizeOf(u16), 64);
        self.ctx_kv_s = try self.arena.alloc(max_ctx_chunk * (2 * kv_ch) * @sizeOf(u16), 64);
        self.ctx_pos_s = try self.arena.alloc(max_ctx_chunk * @sizeOf(u32), 64);
        self.ctx_slot_s = try self.arena.alloc(max_ctx_chunk * @sizeOf(i32), 64);
        self.block_ids_s = try self.arena.alloc(max_rows * @sizeOf(u32), 64);
        self.block_pos_s = try self.arena.alloc(max_rows * @sizeOf(u32), 64);
        self.block_slots_s = try self.arena.alloc(max_rows * @sizeOf(i32), 64);
        self.seq_lens_s = try self.arena.alloc(m_cfg.max_reqs * @sizeOf(u32), 64);
        self.resid_s = try self.arena.alloc(max_rows * H * @sizeOf(f32), 64);
        self.xn_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.qkv_s = try self.arena.alloc(max_rows * (q_ch + 2 * kv_ch) * @sizeOf(u16), 64);
        self.q_s = try self.arena.alloc(max_rows * q_ch * @sizeOf(u16), 64);
        self.attn_out_s = try self.arena.alloc(max_rows * q_ch * @sizeOf(u16), 64);
        self.delta_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.gu_s = try self.arena.alloc(max_rows * 2 * inter * @sizeOf(u16), 64);
        self.act_s = try self.arena.alloc(max_rows * inter * @sizeOf(u16), 64);
        self.backbone_out_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.part_m_s = try self.arena.alloc(max_rows * nh * max_splits * @sizeOf(f32), 64);
        self.part_l_s = try self.arena.alloc(max_rows * nh * max_splits * @sizeOf(f32), 64);
        self.part_o_s = try self.arena.alloc(max_rows * nh * max_splits * D * @sizeOf(f32), 64);
        self.f_rnn_s = try self.arena.alloc(m_cfg.max_reqs * H * @sizeOf(u16), 64);
        self.ctx_h_s = try self.arena.alloc(m_cfg.max_reqs * (BLOCK - 1) * (3 * R) * @sizeOf(f32), 64);
        self.ctx_f_s = try self.arena.alloc(m_cfg.max_reqs * (3 * R) * @sizeOf(f32), 64);
        self.markov_state_s = try self.arena.alloc(m_cfg.max_reqs * R * @sizeOf(f32), 64);
        self.latent_s = try self.arena.alloc(m_cfg.max_reqs * R * @sizeOf(u16), 64);
        self.base_logits_s = try self.arena.alloc(m_cfg.max_reqs * (BLOCK - 1) * V * @sizeOf(u16), 64);
        self.step_logits_s = try self.arena.alloc(m_cfg.max_reqs * (BLOCK - 1) * V * @sizeOf(u16), 64);
        self.prev_tok_s = try self.arena.alloc(m_cfg.max_reqs * BLOCK * @sizeOf(u32), 64);
        self.out_tok_s = try self.arena.alloc(m_cfg.max_reqs * BLOCK * @sizeOf(u32), 64);

        return self;
    }

    /// Loads real DSpark-3L weights from `.hix2pack` sharing `embed_table`, `embed_norm_w`, and `lm_head_w`
    /// already resident in `MegaModel` VRAM. Folds only `draft_vocab_ids` (hot subset) if provided.
    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        kind: hal.MemKind,
        stream: *hix2pack.Hix2PackStream,
        target_embed_va: u64,
        target_embed_norm_va: u64,
        target_lm_head_va: u64,
        draft_vocab_ids: ?[]const u32,
        max_reqs: usize,
        max_seq_len: usize,
    ) !DsparkModel {
        const meta = stream.header.meta;
        const vocab_rows: usize = if (meta.vocab_size > 0) meta.vocab_size else cfg.vocab_size;
        const m_cfg = DsparkModelConfig{
            .vocab_rows = @intCast(vocab_rows),
            .max_seq_len = max_seq_len,
            .max_reqs = max_reqs,
        };
        const H = m_cfg.hidden_size;
        const inter = m_cfg.intermediate_size;
        const nh = m_cfg.num_heads;
        const nkv = m_cfg.num_kv_heads;
        const D = m_cfg.head_dim;
        const R = m_cfg.markov_rank;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const max_rows: usize = m_cfg.max_reqs * BLOCK;
        const max_ctx_chunk: usize = 64;
        const max_splits: usize = 128;
        const active_vocab: usize = if (draft_vocab_ids) |ids| ids.len else vocab_rows;

        var w_bytes: usize = 256 * 1024 + active_vocab * (R * 2 + 4 + 4) + D * @sizeOf(f64);
        if (target_lm_head_va == 0) {
            w_bytes += active_vocab * H * @sizeOf(u16) + 4096;
        }
        for (stream.entries) |e| {
            if (std.mem.startsWith(u8, e.name, "mtp.")) {
                w_bytes += std.mem.alignForward(usize, @intCast(e.byte_len), 64) + 128;
            }
        }
        var kv_bytes: usize = 0;
        for (0..LAYERS) |li| {
            const win: u32 = if (li < 2) m_cfg.sliding_window else 0;
            const max_span: usize = if (win > 0) (win + BLOCK + 32) else (m_cfg.max_seq_len + BLOCK + 32);
            const max_l_blks: usize = (max_span + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            const n_phys = m_cfg.max_reqs * max_l_blks;
            kv_bytes += n_phys * nkv * 2 * KV_BLOCK_SIZE * D * 2 + m_cfg.max_reqs * max_l_blks * 4 + 4096;
        }
        const scratch_bytes: usize =
            max_ctx_chunk * NUM_TAPS * H * 2 +
            LAYERS * max_ctx_chunk * H * 2 +
            max_ctx_chunk * (2 * kv_ch) * 2 +
            max_rows * (q_ch + 2 * kv_ch + 2 * inter) * 2 +
            max_rows * nh * max_splits * D * 4 +
            m_cfg.max_reqs * (BLOCK - 1) * active_vocab * 4 +
            8 * 1024 * 1024;

        var arena = try ArenaMod.VramArena.init(device, 0, w_bytes + kv_bytes + scratch_bytes, kind);
        errdefer arena.deinit(device);

        const uploadMtp = struct {
            fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *ArenaMod.VramArena, strm: *hix2pack.Hix2PackStream, name: []const u8) !u64 {
                const b = try strm.readEntryAlloc(al, name);
                defer al.free(b);
                return (try ar.allocUpload(dev, b, 64)).va;
            }
        }.go;

        const inv_freq = try allocator.alloc(f64, D / 2);
        errdefer allocator.free(inv_freq);
        for (0..(D / 2)) |i| {
            const exp_val = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(D));
            inv_freq[i] = 1.0 / std.math.pow(f64, m_cfg.rope_theta, exp_val);
        }

        // Fold lm_head[rows] @ hidden_out_{w,b} in FP32 and discard host staging arrays immediately.
        var fold_w_va: u64 = 0;
        var fold_b_va: u64 = 0;
        var hot_ids_va: u64 = 0;
        var hot_ids_s: ?ArenaMod.VramSlice = null;
        var hot_fw_s: ?ArenaMod.VramSlice = null;
        var hot_fb_s: ?ArenaMod.VramSlice = null;
        var hot_vocab_len: u32 = 0;
        var resolved_lm_head_va: u64 = target_lm_head_va;
        var lm_head_compacted: bool = false;
        {
            const lm_bytes = try stream.readEntryAlloc(allocator, "lm_head.weight");
            defer allocator.free(lm_bytes);
            const lm_f16 = std.mem.bytesAsSlice(u16, lm_bytes);
            const how_bytes = try stream.readEntryAlloc(allocator, "mtp.hidden_out_w");
            defer allocator.free(how_bytes);
            const how_f16 = std.mem.bytesAsSlice(u16, how_bytes);
            const hob_bytes = try stream.readEntryAlloc(allocator, "mtp.hidden_out_b");
            defer allocator.free(hob_bytes);
            const hob_f32 = std.mem.bytesAsSlice(f32, hob_bytes);

            const fw = try allocator.alloc(u16, active_vocab * R);
            defer allocator.free(fw);
            const fb = try allocator.alloc(f32, active_vocab);
            defer allocator.free(fb);
            const lm_compact: ?[]u16 = if (target_lm_head_va == 0) try allocator.alloc(u16, active_vocab * H) else null;
            defer if (lm_compact) |lc| allocator.free(lc);

            if (draft_vocab_ids) |ids| {
                for (ids) |id| {
                    if (@as(usize, id) >= vocab_rows) return error.InvalidTokenId;
                }
            } else if (active_vocab > vocab_rows) {
                return error.InvalidTokenId;
            }

            const how_f32 = try allocator.alloc(f32, H * R);
            defer allocator.free(how_f32);
            for (0..(H * R)) |i| {
                how_f32[i] = @floatCast(@as(f16, @bitCast(how_f16[i])));
            }

            const FoldCtx = struct {
                H: usize,
                R: usize,
                lm_f16: []const u16,
                how_f32: []const f32,
                hob_f32: []const f32,
                draft_vocab_ids: ?[]const u32,
                lm_compact: ?[]u16,
                fw: []u16,
                fb: []f32,
            };
            const foldRange = struct {
                fn run(ctx: FoldCtx, row_start: usize, row_end: usize) void {
                    const V8 = @Vector(8, f32);
                    for (row_start..row_end) |row_idx| {
                        const v_row: usize = if (ctx.draft_vocab_ids) |ids| ids[row_idx] else row_idx;
                        const lm_r = ctx.lm_f16[v_row * ctx.H ..][0..ctx.H];
                        if (ctx.lm_compact) |lc| {
                            @memcpy(lc[row_idx * ctx.H ..][0..ctx.H], lm_r);
                        }
                        if (ctx.R == 256) {
                            var b_acc: f32 = 0.0;
                            var acc: [32]V8 = @splat(@as(V8, @splat(0.0)));
                            for (0..ctx.H) |h_i| {
                                const lm_val: f32 = @floatCast(@as(f16, @bitCast(lm_r[h_i])));
                                b_acc = @mulAdd(f32, lm_val, ctx.hob_f32[h_i], b_acc);
                                const xv: V8 = @splat(lm_val);
                                const how_row = ctx.how_f32[h_i * 256 ..][0..256];
                                inline for (0..32) |v| {
                                    const wv: V8 = how_row[v * 8 ..][0..8].*;
                                    acc[v] = @mulAdd(V8, xv, wv, acc[v]);
                                }
                            }
                            ctx.fb[row_idx] = b_acc;
                            const fw_row = ctx.fw[row_idx * 256 ..][0..256];
                            inline for (0..32) |v| {
                                inline for (0..8) |j| {
                                    fw_row[v * 8 + j] = @bitCast(@as(f16, @floatCast(acc[v][j])));
                                }
                            }
                        } else {
                            var b_acc: f32 = 0.0;
                            for (0..ctx.H) |h_i| {
                                const lm_val: f32 = @floatCast(@as(f16, @bitCast(lm_r[h_i])));
                                b_acc = @mulAdd(f32, lm_val, ctx.hob_f32[h_i], b_acc);
                            }
                            ctx.fb[row_idx] = b_acc;
                            for (0..ctx.R) |r_i| {
                                var w_acc: f32 = 0.0;
                                for (0..ctx.H) |h_i| {
                                    const lm_val: f32 = @floatCast(@as(f16, @bitCast(lm_r[h_i])));
                                    w_acc = @mulAdd(f32, lm_val, ctx.how_f32[h_i * ctx.R + r_i], w_acc);
                                }
                                ctx.fw[row_idx * ctx.R + r_i] = @bitCast(@as(f16, @floatCast(w_acc)));
                            }
                        }
                    }
                }
            }.run;

            const fold_ctx = FoldCtx{
                .H = H,
                .R = R,
                .lm_f16 = lm_f16,
                .how_f32 = how_f32,
                .hob_f32 = hob_f32,
                .draft_vocab_ids = draft_vocab_ids,
                .lm_compact = lm_compact,
                .fw = fw,
                .fb = fb,
            };
            const cpu_n = std.Thread.getCpuCount() catch 1;
            const n_threads: usize = if (active_vocab < 256) 1 else @min(@min(cpu_n, 16), active_vocab);
            if (n_threads <= 1) {
                foldRange(fold_ctx, 0, active_vocab);
            } else {
                var threads: [15]std.Thread = undefined;
                var spawned: usize = 0;
                errdefer for (threads[0..spawned]) |t| t.join();
                const chunk = (active_vocab + n_threads - 1) / n_threads;
                for (0..(n_threads - 1)) |ti| {
                    const s = ti * chunk;
                    const e = @min(s + chunk, active_vocab);
                    if (s >= e) break;
                    threads[spawned] = try std.Thread.spawn(.{}, foldRange, .{ fold_ctx, s, e });
                    spawned += 1;
                }
                const tail_s = (n_threads - 1) * chunk;
                if (tail_s < active_vocab) {
                    foldRange(fold_ctx, tail_s, active_vocab);
                }
                for (threads[0..spawned]) |t| t.join();
            }

            if (lm_compact) |lc| {
                const lm_s = try arena.allocUpload(device, std.mem.sliceAsBytes(lc), 64);
                resolved_lm_head_va = lm_s.va;
                lm_head_compacted = true;
            }
            const fw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(fw), 64);
            const fb_s = try arena.allocUpload(device, std.mem.sliceAsBytes(fb), 64);
            fold_w_va = fw_s.va;
            fold_b_va = fb_s.va;
            if (draft_vocab_ids) |ids| {
                const ids_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ids), 64);
                hot_ids_s = ids_s;
                hot_fw_s = fw_s;
                hot_fb_s = fb_s;
                hot_vocab_len = @intCast(ids.len);
                hot_ids_va = ids_s.va;
            }
        }

        var hot_ids_host: ?[]u32 = null;
        errdefer if (hot_ids_host) |hih| allocator.free(hih);
        if (draft_vocab_ids) |ids| {
            hot_ids_host = try allocator.dupe(u32, ids);
        }

        var self = DsparkModel{
            .allocator = allocator,
            .device = device,
            .cfg_m = m_cfg,
            .arena = arena,
            .fuse_weight = &.{},
            .dflare_backbone_w = &.{},
            .dflare_markov_w = &.{},
            .mask_embed = &.{},
            .norm_w = &.{},
            .inv_freq = inv_freq,
            .w1 = &.{},
            .rnn_wt = &.{},
            .rnn_wh = &.{},
            .rnn_wf = &.{},
            .rnn_bias = &.{},
            .fold_w = &.{},
            .fold_b = &.{},
            .embed_table_host = &.{},
            .embed_norm_w_host = &.{},
            .lm_head_w_host = &.{},
            .owns_shared_target = false,
            .has_host_weights = false,
            .layers = undefined,
            .block_tables = undefined,
            .fuse_weight_va = try uploadMtp(allocator, device, &arena, stream, "mtp.fuse_weight"),
            .dflare_backbone_w_va = try uploadMtp(allocator, device, &arena, stream, "mtp.dflare_backbone_w"),
            .dflare_markov_w_va = try uploadMtp(allocator, device, &arena, stream, "mtp.dflare_markov_w"),
            .mask_embed_va = try uploadMtp(allocator, device, &arena, stream, "mtp.mask_embed"),
            .norm_w_va = try uploadMtp(allocator, device, &arena, stream, "mtp.norm_w"),
            .inv_freq_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(inv_freq), 64)).va,
            .w1_va = try uploadMtp(allocator, device, &arena, stream, "mtp.w1"),
            .rnn_wt_va = try uploadMtp(allocator, device, &arena, stream, "mtp.rnn_wt"),
            .rnn_wh_va = try uploadMtp(allocator, device, &arena, stream, "mtp.rnn_wh"),
            .rnn_wf_va = try uploadMtp(allocator, device, &arena, stream, "mtp.rnn_wf"),
            .rnn_bias_va = try uploadMtp(allocator, device, &arena, stream, "mtp.rnn_bias"),
            .fold_w_va = fold_w_va,
            .fold_b_va = fold_b_va,
            .embed_table_va = target_embed_va,
            .embed_norm_w_va = target_embed_norm_va,
            .lm_head_w_va = resolved_lm_head_va,
            .lm_head_compacted = lm_head_compacted,
            .layer_vas = undefined,
            .hot_vocab_len = hot_vocab_len,
            .hot_ids_va = hot_ids_va,
            .hot_fold_w_va = if (hot_vocab_len > 0) fold_w_va else 0,
            .hot_fold_b_va = if (hot_vocab_len > 0) fold_b_va else 0,
            .hot_ids_host = hot_ids_host,
            .hot_ids_s = hot_ids_s,
            .hot_fold_w_s = hot_fw_s,
            .hot_fold_b_s = hot_fb_s,
            .layer_slices = undefined,
            .ctx_taps_s = undefined,
            .ctx_mix_s = undefined,
            .ctx_kv_s = undefined,
            .ctx_pos_s = undefined,
            .ctx_slot_s = undefined,
            .block_ids_s = undefined,
            .block_pos_s = undefined,
            .block_slots_s = undefined,
            .seq_lens_s = undefined,
            .resid_s = undefined,
            .xn_s = undefined,
            .qkv_s = undefined,
            .q_s = undefined,
            .attn_out_s = undefined,
            .delta_s = undefined,
            .gu_s = undefined,
            .act_s = undefined,
            .backbone_out_s = undefined,
            .part_m_s = undefined,
            .part_l_s = undefined,
            .part_o_s = undefined,
            .f_rnn_s = undefined,
            .ctx_h_s = undefined,
            .ctx_f_s = undefined,
            .markov_state_s = undefined,
            .latent_s = undefined,
            .base_logits_s = undefined,
            .step_logits_s = undefined,
            .prev_tok_s = undefined,
            .out_tok_s = undefined,
        };
        self.arena = arena;

        var kbuf: [96]u8 = undefined;
        var inited_bt: usize = 0;
        errdefer {
            for (0..inited_bt) |i| allocator.free(self.block_tables[i]);
        }
        for (0..LAYERS) |li| {
            const win: u32 = if (li < 2) m_cfg.sliding_window else 0;
            const max_span: usize = if (win > 0) (win + BLOCK + 32) else (m_cfg.max_seq_len + BLOCK + 32);
            const max_l_blks: usize = (max_span + KV_BLOCK_SIZE - 1) / KV_BLOCK_SIZE;
            const n_phys: usize = m_cfg.max_reqs * max_l_blks;
            const blk_bytes: usize = @as(usize, nkv) * 2 * KV_BLOCK_SIZE * D * @sizeOf(u16);

            self.block_tables[li] = try allocator.alloc(u32, m_cfg.max_reqs * max_l_blks);
            inited_bt = li + 1;
            for (0..m_cfg.max_reqs) |r| {
                for (0..max_l_blks) |lb| {
                    self.block_tables[li][r * max_l_blks + lb] = @intCast(r * max_l_blks + lb);
                }
            }
            const kv_s = try self.arena.alloc(n_phys * blk_bytes, 128);
            const bt_s = try self.arena.alloc(m_cfg.max_reqs * max_l_blks * @sizeOf(u32), 64);
            try self.arena.copyIn(device, bt_s, std.mem.sliceAsBytes(self.block_tables[li]));
            self.layer_slices[li] = .{ .kv = kv_s, .bt = bt_s };

            self.layer_vas[li] = .{
                .input_ln_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.input_ln_w", .{li})),
                .post_ln_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.post_ln_w", .{li})),
                .qkv_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.qkv_w", .{li})),
                .kvctx_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.kvctx_w", .{li})),
                .o_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.o_w", .{li})),
                .q_norm_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.q_norm_w", .{li})),
                .k_norm_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.k_norm_w", .{li})),
                .kctx_norm_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.kctx_norm_w", .{li})),
                .gate_up_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.gate_up_w", .{li})),
                .down_w_va = try uploadMtp(allocator, device, &self.arena, stream, try std.fmt.bufPrint(&kbuf, "mtp.L{d}.down_w", .{li})),
                .kv_cache_va = kv_s.va,
                .block_table_va = bt_s.va,
                .max_l_blocks = @intCast(max_l_blks),
                .window = win,
            };
        }

        self.ctx_taps_s = try self.arena.alloc(max_ctx_chunk * NUM_TAPS * H * @sizeOf(u16), 64);
        self.ctx_mix_s = try self.arena.alloc(LAYERS * max_ctx_chunk * H * @sizeOf(u16), 64);
        self.ctx_kv_s = try self.arena.alloc(max_ctx_chunk * (2 * kv_ch) * @sizeOf(u16), 64);
        self.ctx_pos_s = try self.arena.alloc(max_ctx_chunk * @sizeOf(u32), 64);
        self.ctx_slot_s = try self.arena.alloc(max_ctx_chunk * @sizeOf(i32), 64);
        self.block_ids_s = try self.arena.alloc(max_rows * @sizeOf(u32), 64);
        self.block_pos_s = try self.arena.alloc(max_rows * @sizeOf(u32), 64);
        self.block_slots_s = try self.arena.alloc(max_rows * @sizeOf(i32), 64);
        self.seq_lens_s = try self.arena.alloc(m_cfg.max_reqs * @sizeOf(u32), 64);
        self.resid_s = try self.arena.alloc(max_rows * H * @sizeOf(f32), 64);
        self.xn_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.qkv_s = try self.arena.alloc(max_rows * (q_ch + 2 * kv_ch) * @sizeOf(u16), 64);
        self.q_s = try self.arena.alloc(max_rows * q_ch * @sizeOf(u16), 64);
        self.attn_out_s = try self.arena.alloc(max_rows * q_ch * @sizeOf(u16), 64);
        self.delta_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.gu_s = try self.arena.alloc(max_rows * 2 * inter * @sizeOf(u16), 64);
        self.act_s = try self.arena.alloc(max_rows * inter * @sizeOf(u16), 64);
        self.backbone_out_s = try self.arena.alloc(max_rows * H * @sizeOf(u16), 64);
        self.part_m_s = try self.arena.alloc(max_rows * nh * max_splits * @sizeOf(f32), 64);
        self.part_l_s = try self.arena.alloc(max_rows * nh * max_splits * @sizeOf(f32), 64);
        self.part_o_s = try self.arena.alloc(max_rows * nh * max_splits * D * @sizeOf(f32), 64);
        self.f_rnn_s = try self.arena.alloc(m_cfg.max_reqs * H * @sizeOf(u16), 64);
        self.ctx_h_s = try self.arena.alloc(m_cfg.max_reqs * (BLOCK - 1) * (3 * R) * @sizeOf(f32), 64);
        self.ctx_f_s = try self.arena.alloc(m_cfg.max_reqs * (3 * R) * @sizeOf(f32), 64);
        self.markov_state_s = try self.arena.alloc(m_cfg.max_reqs * R * @sizeOf(f32), 64);
        self.latent_s = try self.arena.alloc(m_cfg.max_reqs * R * @sizeOf(u16), 64);
        self.base_logits_s = try self.arena.alloc(m_cfg.max_reqs * (BLOCK - 1) * active_vocab * @sizeOf(u16), 64);
        self.step_logits_s = try self.arena.alloc(m_cfg.max_reqs * (BLOCK - 1) * active_vocab * @sizeOf(u16), 64);
        self.prev_tok_s = try self.arena.alloc(m_cfg.max_reqs * BLOCK * @sizeOf(u32), 64);
        self.out_tok_s = try self.arena.alloc(m_cfg.max_reqs * BLOCK * @sizeOf(u32), 64);
        return self;
    }

    pub fn deinit(self: *DsparkModel) void {
        const a = self.allocator;
        for (0..LAYERS) |li| {
            if (self.has_host_weights) {
                a.free(self.layers[li].input_ln_w);
                a.free(self.layers[li].post_ln_w);
                a.free(self.layers[li].qkv_w);
                a.free(self.layers[li].kvctx_w);
                a.free(self.layers[li].o_w);
                a.free(self.layers[li].q_norm_w);
                a.free(self.layers[li].k_norm_w);
                a.free(self.layers[li].kctx_norm_w);
                a.free(self.layers[li].gate_up_w);
                a.free(self.layers[li].down_w);
            }
            a.free(self.block_tables[li]);
        }
        if (self.owns_shared_target) {
            a.free(self.embed_table_host);
            a.free(self.embed_norm_w_host);
            a.free(self.lm_head_w_host);
        }
        if (self.fold_b.len > 0) a.free(self.fold_b);
        if (self.fold_w.len > 0) a.free(self.fold_w);
        if (self.rnn_bias.len > 0) a.free(self.rnn_bias);
        if (self.rnn_wf.len > 0) a.free(self.rnn_wf);
        if (self.rnn_wh.len > 0) a.free(self.rnn_wh);
        if (self.rnn_wt.len > 0) a.free(self.rnn_wt);
        if (self.w1.len > 0) a.free(self.w1);
        if (self.inv_freq.len > 0) a.free(self.inv_freq);
        if (self.norm_w.len > 0) a.free(self.norm_w);
        if (self.mask_embed.len > 0) a.free(self.mask_embed);
        if (self.dflare_markov_w.len > 0) a.free(self.dflare_markov_w);
        if (self.dflare_backbone_w.len > 0) a.free(self.dflare_backbone_w);
        if (self.fuse_weight.len > 0) a.free(self.fuse_weight);
        if (self.hot_ids_host) |hih| a.free(hih);
        self.arena.deinit(self.device);
    }

    pub fn attachHotVocab(self: *DsparkModel, ids: []const u32) !void {
        const R = self.cfg_m.markov_rank;
        const n = ids.len;
        if (n == 0 or n > self.cfg_m.vocab_rows) return error.InvalidArgs;
        const fw_sub = try self.allocator.alloc(u16, n * R);
        defer self.allocator.free(fw_sub);
        const fb_sub = try self.allocator.alloc(f32, n);
        defer self.allocator.free(fb_sub);
        for (ids, 0..) |gid, i| {
            if (gid >= self.cfg_m.vocab_rows) return error.InvalidTokenId;
            @memcpy(fw_sub[i * R ..][0..R], self.fold_w[@as(usize, gid) * R ..][0..R]);
            fb_sub[i] = self.fold_b[gid];
        }
        const ids_s = try self.arena.alloc(n * @sizeOf(u32), 64);
        try self.arena.copyIn(self.device, ids_s, std.mem.sliceAsBytes(ids));
        const fw_s = try self.arena.alloc(n * R * @sizeOf(u16), 64);
        try self.arena.copyIn(self.device, fw_s, std.mem.sliceAsBytes(fw_sub));
        const fb_s = try self.arena.alloc(n * @sizeOf(f32), 64);
        try self.arena.copyIn(self.device, fb_s, std.mem.sliceAsBytes(fb_sub));
        const ids_copy = try self.allocator.dupe(u32, ids);
        if (self.hot_ids_host) |old| self.allocator.free(old);

        self.hot_vocab_len = @intCast(n);
        self.hot_ids_va = ids_s.va;
        self.hot_fold_w_va = fw_s.va;
        self.hot_fold_b_va = fb_s.va;
        self.hot_ids_host = ids_copy;
        self.hot_ids_s = ids_s;
        self.hot_fold_w_s = fw_s;
        self.hot_fold_b_s = fb_s;
    }

    fn computeContextSlots(self: *const DsparkModel, li: usize, req: usize, positions: []const u32, out_slots: []i32) void {
        const lv = &self.layer_vas[li];
        const max_l: usize = lv.max_l_blocks;
        const bt = self.block_tables[li][req * max_l ..][0..max_l];
        for (positions, 0..) |pos, i| {
            const lb_raw: usize = @as(usize, pos) / KV_BLOCK_SIZE;
            const lb: usize = lb_raw % max_l;
            const off: usize = @as(usize, pos) % KV_BLOCK_SIZE;
            out_slots[i] = @intCast(bt[lb] * KV_BLOCK_SIZE + off);
        }
    }

    pub fn precomputeContextKv(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: ?*hal.Signal,
        k: DsparkKernels,
        taps_bf16: []const u16,
        positions: []const u32,
        req: usize,
    ) !void {
        const H = self.cfg_m.hidden_size;
        const n = positions.len;
        if (n == 0 or n > 64) return error.InvalidArgs;
        if (taps_bf16.len != n * NUM_TAPS * H) return error.InvalidArgs;
        try self.arena.copyIn(self.device, .{ .va = self.ctx_taps_s.va, .offset = self.ctx_taps_s.offset, .size = n * NUM_TAPS * H * @sizeOf(u16) }, std.mem.sliceAsBytes(taps_bf16));
        try self.precomputeContextKvAtVa(q, sig, k, self.ctx_taps_s.va, positions, req);
    }

    pub fn precomputeContextKvDevice(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: ?*hal.Signal,
        k: DsparkKernels,
        taps_bf16_va: u64,
        positions: []const u32,
        req: usize,
    ) !void {
        const n = positions.len;
        if (n == 0 or n > 64) return error.InvalidArgs;
        try self.precomputeContextKvAtVa(q, sig, k, taps_bf16_va, positions, req);
    }

    fn precomputeContextKvAtVa(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: ?*hal.Signal,
        k: DsparkKernels,
        taps_bf16_va: u64,
        positions: []const u32,
        req: usize,
    ) !void {
        const H = self.cfg_m.hidden_size;
        const kv_ch = self.cfg_m.num_kv_heads * self.cfg_m.head_dim;
        const n = positions.len;
        if (n == 0 or n > 64) return error.InvalidArgs;

        try self.arena.copyIn(self.device, .{ .va = self.ctx_pos_s.va, .offset = self.ctx_pos_s.offset, .size = n * @sizeOf(u32) }, std.mem.sliceAsBytes(positions));

        const n_u32: u32 = @intCast(n);
        const mix_args = abi.Hix2DsparkMixRmsArgs{
            .taps_bf16_va = taps_bf16_va,
            .fuse_weight_va = self.fuse_weight_va,
            .norm_w_va = self.dflare_backbone_w_va,
            .out_va = self.ctx_mix_s.va,
            .alpha_row0 = 0,
            .num_layers = LAYERS,
            .num_rows = n_u32,
            .hidden_size = H,
            .eps = self.cfg_m.rms_eps,
            .pad = 0,
        };
        try self.device.submitKernel(q, k.mix_rms, .{ n_u32, 1, 1 }, .{ 288, 1, 1 }, 0, std.mem.asBytes(&mix_args), null);

        const slots = try self.allocator.alloc(i32, n);
        defer self.allocator.free(slots);

        for (0..LAYERS) |li| {
            self.computeContextSlots(li, req, positions, slots);
            try self.arena.copyIn(self.device, .{ .va = self.ctx_slot_s.va, .offset = self.ctx_slot_s.offset, .size = n * @sizeOf(i32) }, std.mem.sliceAsBytes(slots));

            const lin_args = abi.Hix2DsparkLinearArgs{
                .x_va = self.ctx_mix_s.va + @as(u64, li) * n * H * @sizeOf(u16),
                .w_va = self.layer_vas[li].kvctx_w_va,
                .w_row_ids_va = 0,
                .out_va = self.ctx_kv_s.va,
                .rows_m = n_u32,
                .out_n = 2 * kv_ch,
                .k_cols = H,
                .ldx = H,
                .ldo = 2 * kv_ch,
                .out_f32 = 0,
            };
            try self.device.submitKernel(q, k.linear, .{ (2 * kv_ch + 3) / 4, (n_u32 + 7) / 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&lin_args), null);

            const qp = abi.Hix2DsparkQkvPrepArgs{
                .qkv_va = self.ctx_kv_s.va,
                .positions_va = self.ctx_pos_s.va,
                .slots_va = self.ctx_slot_s.va,
                .q_norm_w_va = self.layer_vas[li].q_norm_w_va,
                .k_norm_w_va = self.layer_vas[li].kctx_norm_w_va,
                .inv_freq_va = self.inv_freq_va,
                .q_out_va = 0,
                .kv_cache_va = self.layer_vas[li].kv_cache_va,
                .rows = n_u32,
                .q_heads = 0,
                .kv_heads = self.cfg_m.num_kv_heads,
                .block_size = KV_BLOCK_SIZE,
                .eps = self.cfg_m.rms_eps,
                .pad = 0,
            };
            const end_sig: ?*hal.Signal = if (li + 1 == LAYERS) sig else null;
            try self.device.submitKernel(q, k.qkv_prep, .{ n_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qp), end_sig);
        }
        if (sig) |sg| try self.device.waitSignal(q, sg, 10_000_000_000);
    }

    pub fn runDraftStep(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: DsparkKernels,
        anchor_tok: u32,
        anchor_pos: u32,
        last_tap_bf16: []const u16,
        n_steps: u32,
        use_hot_vocab: bool,
        out_draft_toks: []u32,
        out_backbone_f16: ?[]u16,
        out_step_logits_f16: ?[]u16,
        out_backbone_ns: ?*i64,
        out_head_ns: ?*i64,
    ) !void {
        return self.runDraftStepForReq(
            q,
            sig,
            k,
            0,
            anchor_tok,
            anchor_pos,
            last_tap_bf16,
            0,
            n_steps,
            use_hot_vocab,
            out_draft_toks,
            out_backbone_f16,
            out_step_logits_f16,
            out_backbone_ns,
            out_head_ns,
        );
    }

    pub fn runDraftStepForReq(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: DsparkKernels,
        req: usize,
        anchor_tok: u32,
        anchor_pos: u32,
        last_tap_bf16: ?[]const u16,
        last_tap_va_override: u64,
        n_steps: u32,
        use_hot_vocab: bool,
        out_draft_toks: []u32,
        out_backbone_f16: ?[]u16,
        out_step_logits_f16: ?[]u16,
        out_backbone_ns: ?*i64,
        out_head_ns: ?*i64,
    ) !void {
        return self.runDraftStepForReqEx(
            q,
            sig,
            k,
            req,
            anchor_tok,
            anchor_pos,
            last_tap_bf16,
            last_tap_va_override,
            n_steps,
            use_hot_vocab,
            null,
            null,
            out_draft_toks,
            out_backbone_f16,
            out_step_logits_f16,
            out_backbone_ns,
            out_head_ns,
        );
    }

    pub fn runDraftStepForReqSampled(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: DsparkKernels,
        req: usize,
        anchor_tok: u32,
        anchor_pos: u32,
        last_tap_bf16: ?[]const u16,
        n_steps: u32,
        use_hot_vocab: bool,
        sampling: prefill.SamplingParams,
        rng_state: *u64,
        out_draft_toks: []u32,
        out_step_logits_f16: []u16,
    ) !void {
        return self.runDraftStepForReqEx(
            q,
            sig,
            k,
            req,
            anchor_tok,
            anchor_pos,
            last_tap_bf16,
            0,
            n_steps,
            use_hot_vocab,
            sampling,
            rng_state,
            out_draft_toks,
            null,
            out_step_logits_f16,
            null,
            null,
        );
    }

    fn runDraftStepForReqEx(
        self: *DsparkModel,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: DsparkKernels,
        req: usize,
        anchor_tok: u32,
        anchor_pos: u32,
        last_tap_bf16: ?[]const u16,
        last_tap_va_override: u64,
        n_steps: u32,
        use_hot_vocab: bool,
        sampling: ?prefill.SamplingParams,
        rng_state: ?*u64,
        out_draft_toks: []u32,
        out_backbone_f16: ?[]u16,
        out_step_logits_f16: ?[]u16,
        out_backbone_ns: ?*i64,
        out_head_ns: ?*i64,
    ) !void {
        const H = self.cfg_m.hidden_size;
        const inter = self.cfg_m.intermediate_size;
        const nh = self.cfg_m.num_heads;
        const nkv = self.cfg_m.num_kv_heads;
        const D = self.cfg_m.head_dim;
        const R = self.cfg_m.markov_rank;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const rows_u32: u32 = BLOCK;
        const seq_len: u32 = anchor_pos + @as(u32, BLOCK);

        if (req >= self.cfg_m.max_reqs) return error.InvalidArgs;
        if (n_steps == 0 or n_steps >= BLOCK or out_draft_toks.len != n_steps) return error.InvalidArgs;
        if (last_tap_va_override == 0) {
            const tap = last_tap_bf16 orelse return error.InvalidArgs;
            if (tap.len != NUM_TAPS * H) return error.InvalidArgs;
        }

        // Upload anchor block inputs + last tap row
        var block_ids: [BLOCK]u32 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        block_ids[0] = anchor_tok;
        var block_pos: [BLOCK]u32 = undefined;
        for (0..BLOCK) |bi| block_pos[bi] = anchor_pos + @as(u32, @intCast(bi));
        var seq_lens: [1]u32 = .{seq_len};

        try self.arena.copyIn(self.device, .{ .va = self.block_ids_s.va, .offset = self.block_ids_s.offset, .size = BLOCK * @sizeOf(u32) }, std.mem.sliceAsBytes(&block_ids));
        try self.arena.copyIn(self.device, .{ .va = self.block_pos_s.va, .offset = self.block_pos_s.offset, .size = BLOCK * @sizeOf(u32) }, std.mem.sliceAsBytes(&block_pos));
        try self.arena.copyIn(self.device, .{ .va = self.seq_lens_s.va, .offset = self.seq_lens_s.offset, .size = @sizeOf(u32) }, std.mem.sliceAsBytes(&seq_lens));
        if (last_tap_va_override == 0) {
            try self.arena.copyIn(self.device, .{ .va = self.ctx_taps_s.va, .offset = self.ctx_taps_s.offset, .size = NUM_TAPS * H * @sizeOf(u16) }, std.mem.sliceAsBytes(last_tap_bf16.?));
        }

        const t0 = decode.nowNs();
        // 1. Backbone: embed_block + 3 bidirectional layers
        const emb_args = abi.Hix2DsparkEmbedBlockArgs{
            .ids_va = self.block_ids_s.va,
            .embed_va = self.embed_table_va,
            .embed_norm_w_va = self.embed_norm_w_va,
            .mask_embed_va = self.mask_embed_va,
            .in_norm_w_va = self.layer_vas[0].input_ln_w_va,
            .resid_va = self.resid_s.va,
            .xn_va = self.xn_s.va,
            .vocab_rows = self.cfg_m.vocab_rows,
            .rows = rows_u32,
            .block_size = BLOCK,
            .hidden_size = H,
            .eps = self.cfg_m.rms_eps,
            .pad = 0,
        };
        try self.device.submitKernel(q, k.embed_block, .{ rows_u32, 1, 1 }, .{ 288, 1, 1 }, 0, std.mem.asBytes(&emb_args), null);

        var slots: [BLOCK]i32 = undefined;
        for (0..LAYERS) |li| {
            const lv = &self.layer_vas[li];
            self.computeContextSlots(li, req, &block_pos, &slots);
            try self.arena.copyIn(self.device, .{ .va = self.block_slots_s.va, .offset = self.block_slots_s.offset, .size = BLOCK * @sizeOf(i32) }, std.mem.sliceAsBytes(&slots));

            const qkv_lin = abi.Hix2DsparkLinearArgs{
                .x_va = self.xn_s.va,
                .w_va = lv.qkv_w_va,
                .w_row_ids_va = 0,
                .out_va = self.qkv_s.va,
                .rows_m = rows_u32,
                .out_n = q_ch + 2 * kv_ch,
                .k_cols = H,
                .ldx = H,
                .ldo = q_ch + 2 * kv_ch,
                .out_f32 = 0,
            };
            try self.device.submitKernel(q, k.linear, .{ (q_ch + 2 * kv_ch + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qkv_lin), null);

            const qp = abi.Hix2DsparkQkvPrepArgs{
                .qkv_va = self.qkv_s.va,
                .positions_va = self.block_pos_s.va,
                .slots_va = self.block_slots_s.va,
                .q_norm_w_va = lv.q_norm_w_va,
                .k_norm_w_va = lv.k_norm_w_va,
                .inv_freq_va = self.inv_freq_va,
                .q_out_va = self.q_s.va,
                .kv_cache_va = lv.kv_cache_va,
                .rows = rows_u32,
                .q_heads = nh,
                .kv_heads = nkv,
                .block_size = KV_BLOCK_SIZE,
                .eps = self.cfg_m.rms_eps,
                .pad = 0,
            };
            try self.device.submitKernel(q, k.qkv_prep, .{ rows_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qp), null);

            const p_lo: u32 = if (seq_len > 8) (seq_len - 8) else 0;
            const start_tok: u32 = if (lv.window > 0 and p_lo > lv.window) (p_lo - lv.window) else 0;
            const blk_sz_u32: u32 = @intCast(KV_BLOCK_SIZE);
            const n_blks: u32 = if (seq_len > start_tok) (((seq_len + blk_sz_u32 - 1) / blk_sz_u32) - (start_tok / blk_sz_u32)) else 1;
            const splits: u32 = @min(n_blks, 32);

            const sp = abi.Hix2DsparkAttnSplitArgs{
                .q_va = self.q_s.va,
                .kv_cache_va = lv.kv_cache_va,
                .block_table_va = lv.block_table_va + @as(u64, req) * lv.max_l_blocks * @sizeOf(u32),
                .seq_lens_va = self.seq_lens_s.va,
                .part_m_va = self.part_m_s.va,
                .part_l_va = self.part_l_s.va,
                .part_o_va = self.part_o_s.va,
                .num_reqs = 1,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = D,
                .block_size = KV_BLOCK_SIZE,
                .max_l_blocks = lv.max_l_blocks,
                .window = lv.window,
                .splits = splits,
                .max_splits = 128,
                .pad = 0,
            };
            try self.device.submitKernel(q, k.attn_split, .{ splits, nkv, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&sp), null);

            const cb = abi.Hix2DsparkAttnCombineArgs{
                .part_m_va = self.part_m_s.va,
                .part_l_va = self.part_l_s.va,
                .part_o_va = self.part_o_s.va,
                .out_va = self.attn_out_s.va,
                .num_reqs = 1,
                .num_heads = nh,
                .head_dim = D,
                .splits = splits,
                .max_splits = 128,
                .pad = 0,
            };
            try self.device.submitKernel(q, k.attn_combine, .{ nh, rows_u32, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&cb), null);

            const o_lin = abi.Hix2DsparkLinearArgs{
                .x_va = self.attn_out_s.va,
                .w_va = lv.o_w_va,
                .w_row_ids_va = 0,
                .out_va = self.delta_s.va,
                .rows_m = rows_u32,
                .out_n = H,
                .k_cols = q_ch,
                .ldx = q_ch,
                .ldo = H,
                .out_f32 = 0,
            };
            try self.device.submitKernel(q, k.linear, .{ (H + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&o_lin), null);

            const ar1 = abi.Hix2DsparkAddRmsNormArgs{
                .resid_va = self.resid_s.va,
                .delta_va = self.delta_s.va,
                .norm_w_va = lv.post_ln_w_va,
                .out_va = self.xn_s.va,
                .rows = rows_u32,
                .hidden_size = H,
                .eps = self.cfg_m.rms_eps,
                .pad = 0,
            };
            try self.device.submitKernel(q, k.add_rmsnorm, .{ rows_u32, 1, 1 }, .{ 288, 1, 1 }, 0, std.mem.asBytes(&ar1), null);

            const gu_lin = abi.Hix2DsparkLinearArgs{
                .x_va = self.xn_s.va,
                .w_va = lv.gate_up_w_va,
                .w_row_ids_va = 0,
                .out_va = self.gu_s.va,
                .rows_m = rows_u32,
                .out_n = 2 * inter,
                .k_cols = H,
                .ldx = H,
                .ldo = 2 * inter,
                .out_f32 = 0,
            };
            try self.device.submitKernel(q, k.linear, .{ (2 * inter + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gu_lin), null);

            const total_quads: u32 = rows_u32 * (inter / 4);
            const sm = abi.Hix2DsparkSiluMulArgs{
                .gu_va = self.gu_s.va,
                .out_va = self.act_s.va,
                .total_quads = total_quads,
                .pad = 0,
            };
            try self.device.submitKernel(q, k.silu_mul, .{ (total_quads + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sm), null);

            const dn_lin = abi.Hix2DsparkLinearArgs{
                .x_va = self.act_s.va,
                .w_va = lv.down_w_va,
                .w_row_ids_va = 0,
                .out_va = self.delta_s.va,
                .rows_m = rows_u32,
                .out_n = H,
                .k_cols = inter,
                .ldx = inter,
                .ldo = H,
                .out_f32 = 0,
            };
            try self.device.submitKernel(q, k.linear, .{ (H + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dn_lin), null);

            const last = (li + 1 == LAYERS);
            const ar2 = abi.Hix2DsparkAddRmsNormArgs{
                .resid_va = self.resid_s.va,
                .delta_va = self.delta_s.va,
                .norm_w_va = if (last) self.norm_w_va else self.layer_vas[li + 1].input_ln_w_va,
                .out_va = if (last) self.backbone_out_s.va else self.xn_s.va,
                .rows = rows_u32,
                .hidden_size = H,
                .eps = self.cfg_m.rms_eps,
                .pad = 0,
            };
            const bb_sig: ?*hal.Signal = if (last and (out_backbone_ns != null or out_backbone_f16 != null)) sig else null;
            try self.device.submitKernel(q, k.add_rmsnorm, .{ rows_u32, 1, 1 }, .{ 288, 1, 1 }, 0, std.mem.asBytes(&ar2), bb_sig);
        }
        if (out_backbone_ns != null or out_backbone_f16 != null) {
            try self.device.waitSignal(q, sig, 10_000_000_000);
        }
        const t1 = decode.nowNs();
        if (out_backbone_ns) |obn| obn.* = @intCast(t1 - t0);
        if (out_backbone_f16) |obb| {
            try self.arena.copyOut(self.device, std.mem.sliceAsBytes(obb), .{ .va = self.backbone_out_s.va, .offset = self.backbone_out_s.offset, .size = BLOCK * H * @sizeOf(u16) });
        }

        // 2. Recurrent Markov Head (n_steps over anchor + masks 1..n_steps)
        const th0 = decode.nowNs();
        const active_vocab: u32 = if (use_hot_vocab and self.hot_vocab_len > 0) self.hot_vocab_len else self.cfg_m.vocab_rows;
        const w_ids_va: u64 = if (use_hot_vocab and self.hot_vocab_len > 0) self.hot_ids_va else 0;
        const fw_va: u64 = if (use_hot_vocab and self.hot_vocab_len > 0) self.hot_fold_w_va else self.fold_w_va;
        const fb_va: u64 = if (use_hot_vocab and self.hot_vocab_len > 0) self.hot_fold_b_va else self.fold_b_va;
        const mask_rows_va = self.backbone_out_s.va + @as(u64, H) * @sizeOf(u16); // rows 1..n_steps

        // f_rnn from last committed target taps (row = LAYERS in fuse_weight)
        const mix_f = abi.Hix2DsparkMixRmsArgs{
            .taps_bf16_va = if (last_tap_va_override != 0) last_tap_va_override else self.ctx_taps_s.va,
            .fuse_weight_va = self.fuse_weight_va,
            .norm_w_va = self.dflare_markov_w_va,
            .out_va = self.f_rnn_s.va,
            .alpha_row0 = LAYERS,
            .num_layers = 1,
            .num_rows = 1,
            .hidden_size = H,
            .eps = self.cfg_m.rms_eps,
            .pad = 0,
        };
        try self.device.submitKernel(q, k.mix_rms, .{ 1, 1, 1 }, .{ 288, 1, 1 }, 0, std.mem.asBytes(&mix_f), null);

        // Base logits (n_steps rows x active_vocab), ctx_h, ctx_f
        const base_lin = abi.Hix2DsparkLinearArgs{
            .x_va = mask_rows_va,
            .w_va = self.lm_head_w_va,
            .w_row_ids_va = if (self.lm_head_compacted) 0 else w_ids_va,
            .out_va = self.base_logits_s.va,
            .rows_m = n_steps,
            .out_n = active_vocab,
            .k_cols = H,
            .ldx = H,
            .ldo = active_vocab,
            .out_f32 = 0,
        };
        try self.device.submitKernel(q, k.linear, .{ (active_vocab + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&base_lin), null);

        const ch_lin = abi.Hix2DsparkLinearArgs{
            .x_va = mask_rows_va,
            .w_va = self.rnn_wh_va,
            .w_row_ids_va = 0,
            .out_va = self.ctx_h_s.va,
            .rows_m = n_steps,
            .out_n = 3 * R,
            .k_cols = H,
            .ldx = H,
            .ldo = 3 * R,
            .out_f32 = 1,
        };
        try self.device.submitKernel(q, k.linear, .{ (3 * R + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ch_lin), null);

        const cf_lin = abi.Hix2DsparkLinearArgs{
            .x_va = self.f_rnn_s.va,
            .w_va = self.rnn_wf_va,
            .w_row_ids_va = 0,
            .out_va = self.ctx_f_s.va,
            .rows_m = 1,
            .out_n = 3 * R,
            .k_cols = H,
            .ldx = H,
            .ldo = 3 * R,
            .out_f32 = 1,
        };
        try self.device.submitKernel(q, k.linear, .{ (3 * R + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&cf_lin), null);

        try self.arena.copyIn(self.device, .{ .va = self.prev_tok_s.va, .offset = self.prev_tok_s.offset, .size = @sizeOf(u32) }, std.mem.asBytes(&anchor_tok));

        const stochastic = if (sampling) |sp| (sp.temperature > 0.0 and rng_state != null and out_step_logits_f16 != null) else false;
        if (stochastic) {
            const sp = sampling.?;
            const rng = rng_state.?;
            const osl = out_step_logits_f16.?;
            const q_f32 = try self.allocator.alloc(f32, active_vocab);
            defer self.allocator.free(q_f32);
            const q_probs = try self.allocator.alloc(f64, active_vocab);
            defer self.allocator.free(q_probs);
            const tmp_idx = try self.allocator.alloc(usize, active_vocab);
            defer self.allocator.free(tmp_idx);

            for (0..n_steps) |si| {
                const si_u32: u32 = @intCast(si);
                const mstep = abi.Hix2DsparkMarkovStepArgs{
                    .prev_tok_va = self.prev_tok_s.va,
                    .state_va = self.markov_state_s.va,
                    .w1_va = self.w1_va,
                    .rnn_wt_va = self.rnn_wt_va,
                    .rnn_bias_va = self.rnn_bias_va,
                    .ctx_h_va = self.ctx_h_s.va,
                    .ctx_f_va = self.ctx_f_s.va,
                    .latent_va = self.latent_s.va,
                    .w1_rows = self.cfg_m.vocab_rows,
                    .prev_stride = 1,
                    .step = si_u32,
                    .nsteps = n_steps,
                    .first = if (si == 0) 1 else 0,
                    .pad = 0,
                };
                try self.device.submitKernel(q, k.markov_step, .{ 1, 1, 1 }, .{ R, 1, 1 }, 0, std.mem.asBytes(&mstep), null);

                const step_off = @as(u64, si) * active_vocab * @sizeOf(u16);
                const logits_out_va = self.step_logits_s.va + step_off;
                const hlog = abi.Hix2DsparkHeadLogitsArgs{
                    .base_va = self.base_logits_s.va,
                    .latent_va = self.latent_s.va,
                    .fold_w_va = fw_va,
                    .fold_b_va = fb_va,
                    .logits_va = logits_out_va,
                    .ld_base = active_vocab,
                    .ld_logits = active_vocab,
                    .step = si_u32,
                    .nsteps = n_steps,
                    .num_reqs = 1,
                    .vocab_size = active_vocab,
                    .softcap = self.cfg_m.softcap,
                    .pad = 0,
                };
                try self.device.submitKernel(q, k.head_logits, .{ (active_vocab + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&hlog), sig);
                try self.device.waitSignal(q, sig, 10_000_000_000);

                const row_f16 = osl[si * active_vocab ..][0..active_vocab];
                try self.arena.copyOut(self.device, std.mem.sliceAsBytes(row_f16), .{
                    .va = logits_out_va,
                    .offset = self.step_logits_s.offset + @as(usize, @intCast(step_off)),
                    .size = active_vocab * @sizeOf(u16),
                });
                for (row_f16, 0..) |hv, vi| q_f32[vi] = @floatCast(@as(f16, @bitCast(hv)));
                softmaxTempF64(q_f32, @floatCast(sp.temperature), q_probs);
                applyTopKTopP(q_probs, sp.top_k, @floatCast(sp.top_p), tmp_idx);
                const li = sampleCategorical(q_probs, rng);
                const tok: u32 = if (use_hot_vocab and self.hot_ids_host != null) self.hot_ids_host.?[li] else @intCast(li);
                out_draft_toks[si] = tok;
                if (si + 1 < n_steps) {
                    try self.arena.copyIn(self.device, .{ .va = self.prev_tok_s.va, .offset = self.prev_tok_s.offset, .size = @sizeOf(u32) }, std.mem.asBytes(&tok));
                }
            }
            const th1 = decode.nowNs();
            if (out_head_ns) |ohn| ohn.* = @intCast(th1 - th0);
        } else {
            for (0..n_steps) |si| {
                const si_u32: u32 = @intCast(si);
                const prev_va: u64 = if (si == 0)
                    self.prev_tok_s.va
                else
                    (self.out_tok_s.va + @as(u64, si - 1) * @sizeOf(u32));

                const mstep = abi.Hix2DsparkMarkovStepArgs{
                    .prev_tok_va = prev_va,
                    .state_va = self.markov_state_s.va,
                    .w1_va = self.w1_va,
                    .rnn_wt_va = self.rnn_wt_va,
                    .rnn_bias_va = self.rnn_bias_va,
                    .ctx_h_va = self.ctx_h_s.va,
                    .ctx_f_va = self.ctx_f_s.va,
                    .latent_va = self.latent_s.va,
                    .w1_rows = self.cfg_m.vocab_rows,
                    .prev_stride = 1,
                    .step = si_u32,
                    .nsteps = n_steps,
                    .first = if (si == 0) 1 else 0,
                    .pad = 0,
                };
                try self.device.submitKernel(q, k.markov_step, .{ 1, 1, 1 }, .{ R, 1, 1 }, 0, std.mem.asBytes(&mstep), null);

                const logits_out_va = self.step_logits_s.va + (if (out_step_logits_f16 != null) @as(u64, si) * active_vocab * @sizeOf(u16) else 0);
                const hlog = abi.Hix2DsparkHeadLogitsArgs{
                    .base_va = self.base_logits_s.va,
                    .latent_va = self.latent_s.va,
                    .fold_w_va = fw_va,
                    .fold_b_va = fb_va,
                    .logits_va = logits_out_va,
                    .ld_base = active_vocab,
                    .ld_logits = active_vocab,
                    .step = si_u32,
                    .nsteps = n_steps,
                    .num_reqs = 1,
                    .vocab_size = active_vocab,
                    .softcap = self.cfg_m.softcap,
                    .pad = 0,
                };
                try self.device.submitKernel(q, k.head_logits, .{ (active_vocab + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&hlog), null);

                const amax = abi.Hix2DsparkArgmaxArgs{
                    .logits_va = logits_out_va,
                    .vocab_ids_va = w_ids_va,
                    .out_tok_va = self.out_tok_s.va + @as(u64, si) * @sizeOf(u32),
                    .ld_logits = active_vocab,
                    .vocab_size = active_vocab,
                    .num_reqs = 1,
                    .pad = 0,
                };
                const end_sig: ?*hal.Signal = if (si + 1 == n_steps) sig else null;
                try self.device.submitKernel(q, k.argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&amax), end_sig);
            }
            try self.device.waitSignal(q, sig, 10_000_000_000);
            const th1 = decode.nowNs();
            if (out_head_ns) |ohn| ohn.* = @intCast(th1 - th0);

            try self.arena.copyOut(self.device, std.mem.sliceAsBytes(out_draft_toks), .{ .va = self.out_tok_s.va, .offset = self.out_tok_s.offset, .size = n_steps * @sizeOf(u32) });
            if (out_step_logits_f16) |osl| {
                try self.arena.copyOut(self.device, std.mem.sliceAsBytes(osl), .{ .va = self.step_logits_s.va, .offset = self.step_logits_s.offset, .size = n_steps * active_vocab * @sizeOf(u16) });
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Exact CPU FP64 Reference Oracle for DSpark (Gate 1)
// ---------------------------------------------------------------------------

fn bf16ToF64(b: u16) f64 {
    return @floatCast(@as(f32, @bitCast(@as(u32, b) << 16)));
}

fn evalMixRmsCpuF64(
    taps_bf16: []const u16,
    fuse_weight: []const f32,
    alpha_row: usize,
    norm_w: []const u16,
    H: usize,
    eps: f64,
    out_f64: []f64,
) void {
    var a: [4]f64 = undefined;
    var mx: f64 = -std.math.inf(f64);
    for (0..4) |t| {
        a[t] = fuse_weight[alpha_row * 4 + t];
        if (a[t] > mx) mx = a[t];
    }
    var sum: f64 = 0.0;
    for (0..4) |t| {
        a[t] = @exp(a[t] - mx);
        sum += a[t];
    }
    for (0..4) |t| a[t] /= sum;

    var ss: f64 = 0.0;
    for (0..H) |j| {
        var m: f64 = 0.0;
        for (0..4) |t| m += a[t] * bf16ToF64(taps_bf16[t * H + j]);
        out_f64[j] = m;
        ss += m * m;
    }
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
    for (0..H) |j| out_f64[j] *= inv * layer0.f16BitsToF64(norm_w[j]);
}

fn evalQkvPrepCpuF64(
    qkv: []const f64,
    pos: u32,
    q_norm_w: []const u16,
    k_norm_w: []const u16,
    inv_freq: []const f64,
    qh: usize,
    kvh: usize,
    D: usize,
    eps: f64,
    q_out: ?[]f64,
    k_out: []f64,
    v_out: []f64,
) void {
    const two_pi: f64 = 2.0 * std.math.pi;
    for (0..kvh) |h| {
        const src = qkv[(qh + kvh + h) * D ..][0..D];
        @memcpy(v_out[h * D ..][0..D], src);
    }
    var h_i: usize = 0;
    while (h_i < qh + kvh) : (h_i += 1) {
        const is_q = h_i < qh;
        const src = qkv[h_i * D ..][0..D];
        const wt = if (is_q) q_norm_w else k_norm_w;
        var ss: f64 = 0.0;
        for (src) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(D)) + eps);
        const dst = if (is_q) q_out.?[h_i * D ..][0..D] else k_out[(h_i - qh) * D ..][0..D];
        for (0..(D / 2)) |d| {
            const ang = @as(f64, @floatFromInt(pos)) * inv_freq[d];
            const red = ang - @round(ang / two_pi) * two_pi;
            const cs = @cos(red);
            const sn = @sin(red);
            const y0 = src[d] * inv * layer0.f16BitsToF64(wt[d]);
            const y1 = src[d + D / 2] * inv * layer0.f16BitsToF64(wt[d + D / 2]);
            dst[d] = y0 * cs - y1 * sn;
            dst[d + D / 2] = y1 * cs + y0 * sn;
        }
    }
}

fn evalDsparkCpuF64(
    m: *const DsparkModel,
    ctx_taps_bf16: []const u16,
    ctx_pos: []const u32,
    anchor_tok: u32,
    anchor_pos: u32,
    last_tap_bf16: []const u16,
    n_steps: usize,
    vocab_ids: ?[]const u32,
    out_backbone_f32: []f32,
    out_logits_f32: []f32,
    out_toks: []u32,
) !void {
    const a = m.allocator;
    const H = m.cfg_m.hidden_size;
    const inter = m.cfg_m.intermediate_size;
    const nh = m.cfg_m.num_heads;
    const nkv = m.cfg_m.num_kv_heads;
    const D = m.cfg_m.head_dim;
    const R = m.cfg_m.markov_rank;
    const eps: f64 = m.cfg_m.rms_eps;
    const n_ctx = ctx_pos.len;
    const total_seq = n_ctx + BLOCK;
    std.debug.assert(anchor_pos == n_ctx);

    var kv_k: [LAYERS][]f64 = undefined;
    var kv_v: [LAYERS][]f64 = undefined;
    for (0..LAYERS) |li| {
        kv_k[li] = try a.alloc(f64, total_seq * nkv * D);
        kv_v[li] = try a.alloc(f64, total_seq * nkv * D);
    }
    defer for (0..LAYERS) |li| {
        a.free(kv_k[li]);
        a.free(kv_v[li]);
    };

    const tmp_mix = try a.alloc(f64, H);
    defer a.free(tmp_mix);
    const tmp_kv = try a.alloc(f64, 2 * nkv * D);
    defer a.free(tmp_kv);

    for (0..n_ctx) |ci| {
        const row_taps = ctx_taps_bf16[ci * NUM_TAPS * H ..][0 .. NUM_TAPS * H];
        for (0..LAYERS) |li| {
            evalMixRmsCpuF64(row_taps, m.fuse_weight, li, m.dflare_backbone_w[li * H ..][0..H], H, eps, tmp_mix);
            for (0..(2 * nkv * D)) |r| {
                var acc: f64 = 0.0;
                const wrow = m.layers[li].kvctx_w[r * H ..][0..H];
                for (0..H) |c| acc += tmp_mix[c] * layer0.f16BitsToF64(wrow[c]);
                tmp_kv[r] = acc;
            }
            evalQkvPrepCpuF64(
                tmp_kv,
                ctx_pos[ci],
                m.layers[li].q_norm_w,
                m.layers[li].kctx_norm_w,
                m.inv_freq,
                0,
                nkv,
                D,
                eps,
                null,
                kv_k[li][ci * nkv * D ..][0 .. nkv * D],
                kv_v[li][ci * nkv * D ..][0 .. nkv * D],
            );
        }
    }

    const resid = try a.alloc(f64, BLOCK * H);
    defer a.free(resid);
    const xn = try a.alloc(f64, BLOCK * H);
    defer a.free(xn);
    const qkv = try a.alloc(f64, (nh + 2 * nkv) * D);
    defer a.free(qkv);
    const q_buf = try a.alloc(f64, BLOCK * nh * D);
    defer a.free(q_buf);
    const attn_out = try a.alloc(f64, BLOCK * nh * D);
    defer a.free(attn_out);
    const gu = try a.alloc(f64, 2 * inter);
    defer a.free(gu);
    const act = try a.alloc(f64, inter);
    defer a.free(act);

    for (0..BLOCK) |bi| {
        const rdst = resid[bi * H ..][0..H];
        if (bi == 0) {
            const erow = m.embed_table_host[@as(usize, anchor_tok) * H ..][0..H];
            var ss: f64 = 0.0;
            for (erow, 0..) |ev, j| {
                const fv = layer0.f16BitsToF64(ev);
                rdst[j] = fv;
                ss += fv * fv;
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
            for (0..H) |j| rdst[j] *= inv * @as(f64, m.embed_norm_w_host[j]);
        } else {
            for (0..H) |j| rdst[j] = layer0.f16BitsToF64(m.mask_embed[j]);
        }
        var ss: f64 = 0.0;
        for (rdst) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
        for (0..H) |j| xn[bi * H + j] = rdst[j] * inv * layer0.f16BitsToF64(m.layers[0].input_ln_w[j]);
    }

    for (0..LAYERS) |li| {
        const L = &m.layers[li];
        const win: usize = if (li < 2) m.cfg_m.sliding_window else 0;
        for (0..BLOCK) |bi| {
            const xrow = xn[bi * H ..][0..H];
            for (0..((nh + 2 * nkv) * D)) |r| {
                var acc: f64 = 0.0;
                const wrow = L.qkv_w[r * H ..][0..H];
                for (0..H) |c| acc += xrow[c] * layer0.f16BitsToF64(wrow[c]);
                qkv[r] = acc;
            }
            const k_pos = n_ctx + bi;
            evalQkvPrepCpuF64(
                qkv,
                @intCast(k_pos),
                L.q_norm_w,
                L.k_norm_w,
                m.inv_freq,
                nh,
                nkv,
                D,
                eps,
                q_buf[bi * nh * D ..][0 .. nh * D],
                kv_k[li][k_pos * nkv * D ..][0 .. nkv * D],
                kv_v[li][k_pos * nkv * D ..][0 .. nkv * D],
            );
        }
        const start_tok: usize = if (win > 0 and n_ctx > win) (n_ctx - win) else 0;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
        const groups = nh / nkv;
        for (0..BLOCK) |bi| {
            for (0..nh) |qh| {
                const kvh = qh / groups;
                const qvec = q_buf[(bi * nh + qh) * D ..][0..D];
                var mx: f64 = -std.math.inf(f64);
                var lsum: f64 = 0.0;
                const od = attn_out[(bi * nh + qh) * D ..][0..D];
                @memset(od, 0.0);
                for (start_tok..total_seq) |t| {
                    const kvec = kv_k[li][(t * nkv + kvh) * D ..][0..D];
                    const vvec = kv_v[li][(t * nkv + kvh) * D ..][0..D];
                    var s: f64 = 0.0;
                    for (0..D) |d| s += qvec[d] * kvec[d];
                    s *= scale;
                    const nm = @max(mx, s);
                    const al = if (lsum > 0.0) @exp(mx - nm) else 0.0;
                    const pv = @exp(s - nm);
                    lsum = lsum * al + pv;
                    for (0..D) |d| od[d] = od[d] * al + pv * vvec[d];
                    mx = nm;
                }
                for (0..D) |d| od[d] /= lsum;
            }
        }
        for (0..BLOCK) |bi| {
            const arow = attn_out[bi * nh * D ..][0 .. nh * D];
            const rrow = resid[bi * H ..][0..H];
            var ss: f64 = 0.0;
            for (0..H) |r| {
                var acc: f64 = 0.0;
                const wrow = L.o_w[r * nh * D ..][0 .. nh * D];
                for (0..(nh * D)) |c| acc += arow[c] * layer0.f16BitsToF64(wrow[c]);
                rrow[r] += acc;
                ss += rrow[r] * rrow[r];
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
            for (0..H) |r| xn[bi * H + r] = rrow[r] * inv * layer0.f16BitsToF64(L.post_ln_w[r]);

            const xrow = xn[bi * H ..][0..H];
            for (0..(2 * inter)) |r| {
                var acc: f64 = 0.0;
                const wrow = L.gate_up_w[r * H ..][0..H];
                for (0..H) |c| acc += xrow[c] * layer0.f16BitsToF64(wrow[c]);
                gu[r] = acc;
            }
            for (0..inter) |j| {
                const g = gu[2 * j];
                const u = gu[2 * j + 1];
                act[j] = (g / (1.0 + @exp(-g))) * u;
            }
            const nw = if (li + 1 == LAYERS) m.norm_w else m.layers[li + 1].input_ln_w;
            var ss2: f64 = 0.0;
            for (0..H) |r| {
                var acc: f64 = 0.0;
                const wrow = L.down_w[r * inter ..][0..inter];
                for (0..inter) |c| acc += act[c] * layer0.f16BitsToF64(wrow[c]);
                rrow[r] += acc;
                ss2 += rrow[r] * rrow[r];
            }
            const inv2 = 1.0 / @sqrt(ss2 / @as(f64, @floatFromInt(H)) + eps);
            for (0..H) |r| xn[bi * H + r] = rrow[r] * inv2 * layer0.f16BitsToF64(nw[r]);
        }
    }

    for (0..(BLOCK * H)) |i| out_backbone_f32[i] = @floatCast(xn[i]);

    // Markov head
    const act_v: usize = if (vocab_ids) |vi| vi.len else m.cfg_m.vocab_rows;
    evalMixRmsCpuF64(last_tap_bf16, m.fuse_weight, LAYERS, m.dflare_markov_w, H, eps, tmp_mix);
    const cf = try a.alloc(f64, 3 * R);
    defer a.free(cf);
    for (0..(3 * R)) |r| {
        var acc: f64 = 0.0;
        const wrow = m.rnn_wf[r * H ..][0..H];
        for (0..H) |c| acc += tmp_mix[c] * layer0.f16BitsToF64(wrow[c]);
        cf[r] = acc;
    }

    const st = try a.alloc(f64, R);
    defer a.free(st);
    @memset(st, 0.0);
    const xs = try a.alloc(f64, 2 * R);
    defer a.free(xs);
    const lat = try a.alloc(f64, R);
    defer a.free(lat);
    const base = try a.alloc(f64, act_v);
    defer a.free(base);
    const ch = try a.alloc(f64, 3 * R);
    defer a.free(ch);

    var prev_tok = anchor_tok;
    for (0..n_steps) |si| {
        const hrow = xn[(1 + si) * H ..][0..H];
        for (0..act_v) |vi| {
            const gid: usize = if (vocab_ids) |ids| ids[vi] else vi;
            var acc: f64 = 0.0;
            const lrow = m.lm_head_w_host[gid * H ..][0..H];
            for (0..H) |c| acc += hrow[c] * layer0.f16BitsToF64(lrow[c]);
            base[vi] = acc;
        }
        for (0..(3 * R)) |r| {
            var acc: f64 = 0.0;
            const wrow = m.rnn_wh[r * H ..][0..H];
            for (0..H) |c| acc += hrow[c] * layer0.f16BitsToF64(wrow[c]);
            ch[r] = acc;
        }
        for (0..R) |k_i| {
            xs[k_i] = if (si == 0) 0.0 else st[k_i];
            xs[R + k_i] = layer0.f16BitsToF64(m.w1[@as(usize, prev_tok) * R + k_i]);
        }
        for (0..R) |k_i| {
            var ag: f64 = 0.0;
            var ac: f64 = 0.0;
            var ao: f64 = 0.0;
            for (0..(2 * R)) |c| {
                const wr = m.rnn_wt[c * 3 * R ..];
                ag += layer0.f16BitsToF64(wr[k_i]) * xs[c];
                ac += layer0.f16BitsToF64(wr[R + k_i]) * xs[c];
                ao += layer0.f16BitsToF64(wr[2 * R + k_i]) * xs[c];
            }
            ag += m.rnn_bias[k_i] + ch[k_i] + cf[k_i];
            ac += m.rnn_bias[R + k_i] + ch[R + k_i] + cf[R + k_i];
            ao += m.rnn_bias[2 * R + k_i] + ch[2 * R + k_i] + cf[2 * R + k_i];
            const gate = 1.0 / (1.0 + @exp(-ag));
            st[k_i] = gate * xs[k_i] + (1.0 - gate) * std.math.tanh(ac);
            lat[k_i] = std.math.tanh(ao);
        }
        var best_v: f64 = -std.math.inf(f64);
        var best_idx: usize = 0;
        for (0..act_v) |vi| {
            const gid: usize = if (vocab_ids) |ids| ids[vi] else vi;
            const fw_row = m.fold_w[gid * R ..][0..R];
            var dot_v: f64 = 0.0;
            for (0..R) |k_i| dot_v += layer0.f16BitsToF64(fw_row[k_i]) * lat[k_i];
            var x = base[vi] + m.fold_b[gid] + dot_v;
            if (m.cfg_m.softcap > 0.0) {
                const cap: f64 = m.cfg_m.softcap;
                x = std.math.tanh(x / cap) * cap;
            }
            out_logits_f32[si * act_v + vi] = @floatCast(x);
            if (x > best_v) {
                best_v = x;
                best_idx = vi;
            }
        }
        prev_tok = if (vocab_ids) |ids| ids[best_idx] else @intCast(best_idx);
        out_toks[si] = prev_tok;
    }
}

// ---------------------------------------------------------------------------
// Phase 3B DSpark Verification & Benchmark Suite (--dspark)
// ---------------------------------------------------------------------------

pub fn runDsparkSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    dk: DsparkKernels,
    pk: prefill.Phase3Kernels,
    mem_kind: hal.MemKind,
    draft_vocab_path: ?[]const u8,
    out: anytype,
) !void {
    const H = cfg.hidden_size;

    // -----------------------------------------------------------------------
    // Gate 1: DSpark GPU vs CPU FP64 Oracle Parity (Full Vocab + Remapped Hot Vocab)
    // -----------------------------------------------------------------------
    {
        const g1_cfg = DsparkModelConfig{
            .hidden_size = H,
            .intermediate_size = 512,
            .vocab_rows = 4096,
            .max_seq_len = 256,
            .max_reqs = 1,
        };
        var dm1 = try DsparkModel.init(allocator, device, mem_kind, g1_cfg, null, 256);
        defer dm1.deinit();

        var hot_ids: [1024]u32 = undefined;
        for (0..1024) |i| hot_ids[i] = @intCast(i * 3 + 7);
        try dm1.attachHotVocab(&hot_ids);

        const n_ctx: usize = 16;
        const ctx_taps = try allocator.alloc(u16, n_ctx * NUM_TAPS * H);
        defer allocator.free(ctx_taps);
        for (ctx_taps, 0..) |*dst, i| {
            const s = (SEED_BASE + 9500) +% @as(u64, i) *% 0x9E3779B97F4A7C15;
            const m = @as(i64, @intCast((s >> 40) & 0x3FF)) - 512;
            const fv: f32 = @floatCast(@as(f64, @floatFromInt(m)) / 512.0 * 0.4);
            const bits: u32 = @bitCast(fv);
            dst.* = @intCast(bits >> 16);
        }
        var ctx_pos: [n_ctx]u32 = undefined;
        for (0..n_ctx) |ci| ctx_pos[ci] = @intCast(ci);
        try dm1.precomputeContextKv(q, sig, dk, ctx_taps, &ctx_pos, 0);

        const n_steps: usize = 7;
        const anchor_tok: u32 = 42;
        const last_tap = ctx_taps[(n_ctx - 1) * NUM_TAPS * H ..][0 .. NUM_TAPS * H];

        const gpu_bb_u16 = try allocator.alloc(u16, BLOCK * H);
        defer allocator.free(gpu_bb_u16);
        const gpu_bb_f32 = try allocator.alloc(f32, BLOCK * H);
        defer allocator.free(gpu_bb_f32);
        const ref_bb_f32 = try allocator.alloc(f32, BLOCK * H);
        defer allocator.free(ref_bb_f32);

        const gpu_log_full_u16 = try allocator.alloc(u16, n_steps * g1_cfg.vocab_rows);
        defer allocator.free(gpu_log_full_u16);
        const gpu_log_full_f32 = try allocator.alloc(f32, n_steps * g1_cfg.vocab_rows);
        defer allocator.free(gpu_log_full_f32);
        const ref_log_full_f32 = try allocator.alloc(f32, n_steps * g1_cfg.vocab_rows);
        defer allocator.free(ref_log_full_f32);

        var gpu_tok_full: [n_steps]u32 = undefined;
        var ref_tok_full: [n_steps]u32 = undefined;
        try dm1.runDraftStep(q, sig, dk, anchor_tok, n_ctx, last_tap, n_steps, false, &gpu_tok_full, gpu_bb_u16, gpu_log_full_u16, null, null);
        try evalDsparkCpuF64(&dm1, ctx_taps, &ctx_pos, anchor_tok, n_ctx, last_tap, n_steps, null, ref_bb_f32, ref_log_full_f32, &ref_tok_full);

        for (0..(BLOCK * H)) |i| gpu_bb_f32[i] = @floatCast(layer0.f16BitsToF64(gpu_bb_u16[i]));
        for (0..(n_steps * g1_cfg.vocab_rows)) |i| gpu_log_full_f32[i] = @floatCast(layer0.f16BitsToF64(gpu_log_full_u16[i]));
        const bb_st = layer0.compareF32(gpu_bb_f32, ref_bb_f32);
        const lg_st_full = layer0.compareF32(gpu_log_full_f32, ref_log_full_f32);

        var match_full: usize = 0;
        for (0..n_steps) |i| {
            if (gpu_tok_full[i] == ref_tok_full[i]) match_full += 1;
        }
        if (bb_st.rel_l2 > 5.0e-3 or lg_st_full.rel_l2 > 1.0e-2 or match_full != n_steps) {
            try out.print("FAIL dspark_cpu_parity (full V=4096): bb_rel={e:.3} log_rel={e:.3} match={d}/{d}\n", .{
                bb_st.rel_l2, lg_st_full.rel_l2, match_full, n_steps,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] dspark_cpu_parity (full V=4096, K=7): bb_rel_l2={e:.3} logits_rel_l2={e:.3} tok_match={d}/{d}\n", .{
            bb_st.rel_l2, lg_st_full.rel_l2, match_full, n_steps,
        });

        // Hot-vocab parity
        const gpu_log_hot_u16 = try allocator.alloc(u16, n_steps * hot_ids.len);
        defer allocator.free(gpu_log_hot_u16);
        const gpu_log_hot_f32 = try allocator.alloc(f32, n_steps * hot_ids.len);
        defer allocator.free(gpu_log_hot_f32);
        const ref_log_hot_f32 = try allocator.alloc(f32, n_steps * hot_ids.len);
        defer allocator.free(ref_log_hot_f32);
        var gpu_tok_hot: [n_steps]u32 = undefined;
        var ref_tok_hot: [n_steps]u32 = undefined;

        try dm1.precomputeContextKv(q, sig, dk, ctx_taps, &ctx_pos, 0);
        try dm1.runDraftStep(q, sig, dk, anchor_tok, n_ctx, last_tap, n_steps, true, &gpu_tok_hot, null, gpu_log_hot_u16, null, null);
        try evalDsparkCpuF64(&dm1, ctx_taps, &ctx_pos, anchor_tok, n_ctx, last_tap, n_steps, &hot_ids, ref_bb_f32, ref_log_hot_f32, &ref_tok_hot);
        for (0..(n_steps * hot_ids.len)) |i| gpu_log_hot_f32[i] = @floatCast(layer0.f16BitsToF64(gpu_log_hot_u16[i]));
        const lg_st_hot = layer0.compareF32(gpu_log_hot_f32, ref_log_hot_f32);
        var match_hot: usize = 0;
        for (0..n_steps) |i| {
            if (gpu_tok_hot[i] == ref_tok_hot[i]) match_hot += 1;
        }
        if (lg_st_hot.rel_l2 > 1.0e-2 or match_hot != n_steps) {
            try out.print("FAIL dspark_cpu_parity (hot V=1024): log_rel={e:.3} match={d}/{d}\n", .{
                lg_st_hot.rel_l2, match_hot, n_steps,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] dspark_cpu_parity (hot V=1024, K=7): logits_rel_l2={e:.3} tok_match={d}/{d}\n", .{
            lg_st_hot.rel_l2, match_hot, n_steps,
        });
        try out.flush();
    }

    // -----------------------------------------------------------------------
    // Gate 2: Closed-Loop Speculative Decode vs Unspeculated Target (48v target, V=4096)
    // -----------------------------------------------------------------------
    {
        var target = try decode.MegaModel.init(allocator, device, mem_kind, .fp16, 128, 2048);
        defer target.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, 64, &target);
        defer p_ws.deinit(device);

        const g2_cfg = DsparkModelConfig{
            .vocab_rows = VOCAB_SIZE,
            .max_seq_len = 2048,
            .max_reqs = 1,
        };
        var dm = try DsparkModel.init(
            allocator,
            device,
            mem_kind,
            g2_cfg,
            .{
                .embed_table = target.embed_table,
                .embed_norm_w = target.embed_norm_w,
                .lm_head_w = target.lm_head_w,
                .embed_table_va = target.embed_table_va,
                .embed_norm_w_va = target.state_struct.embed_norm_w_va,
                .lm_head_w_va = target.lm_head_w_va,
            },
            768,
        );
        defer dm.deinit();

        var hot_sub: [1024]u32 = undefined;
        for (0..1024) |i| hot_sub[i] = @intCast(i * 4);
        try dm.attachHotVocab(&hot_sub);

        const prompt = [_]u32{ 42, 65, 3640, 101, 2045, 749, 1613, 2755 };
        const n_gen: usize = 16;
        const k_draft: usize = 4;

        var ref_toks: [n_gen]u32 = undefined;
        const single_logits = try allocator.alloc(f32, VOCAB_SIZE);
        defer allocator.free(single_logits);

        try target.resetForKvMode(.fp16);
        var cur_tok: u32 = undefined;
        try prefill.runPrefill48Visit(&target, &p_ws, q, sig, pk, .fp16, &prompt, 64, single_logits, null, &cur_tok);
        for (0..n_gen) |g| {
            ref_toks[g] = argmaxF32(single_logits);
            var step_tok = [_]u32{ref_toks[g]};
            try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, prompt.len + g, &step_tok, single_logits, null);
        }

        // Speculative run
        var spec_toks: [n_gen]u32 = undefined;
        var snap = try prefill.ConvStateSnapshot.init(allocator, &target);
        defer snap.deinit(allocator);

        const cand_toks = try allocator.alloc(u32, k_draft + 1);
        defer allocator.free(cand_toks);
        const ver_logits = try allocator.alloc(f32, (k_draft + 1) * VOCAB_SIZE);
        defer allocator.free(ver_logits);
        const ver_taps = try allocator.alloc(u16, (k_draft + 1) * NUM_TAPS * H);
        defer allocator.free(ver_taps);
        const prompt_taps = try allocator.alloc(u16, prompt.len * NUM_TAPS * H);
        defer allocator.free(prompt_taps);
        const prompt_logits = try allocator.alloc(f32, prompt.len * VOCAB_SIZE);
        defer allocator.free(prompt_logits);
        var prompt_pos: [prompt.len]u32 = undefined;
        for (0..prompt.len) |pi| prompt_pos[pi] = @intCast(pi);

        try target.resetForKvMode(.fp16);
        try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, 0, &prompt, prompt_logits, prompt_taps);
        try dm.precomputeContextKv(q, sig, dk, prompt_taps, &prompt_pos, 0);

        const last_tap_buf = try allocator.alloc(u16, NUM_TAPS * H);
        defer allocator.free(last_tap_buf);
        @memcpy(last_tap_buf, prompt_taps[(prompt.len - 1) * NUM_TAPS * H ..][0 .. NUM_TAPS * H]);

        var anchor_tok: u32 = argmaxF32(prompt_logits[(prompt.len - 1) * VOCAB_SIZE ..][0..VOCAB_SIZE]);
        var emitted: usize = 0;
        var d_buf: [k_draft]u32 = undefined;
        var c_pos_buf: [k_draft + 1]u32 = undefined;

        while (emitted < n_gen) {
            const cur_pos: usize = prompt.len + emitted;
            const k_cur: usize = @min(k_draft, n_gen - emitted);
            try dm.runDraftStep(q, sig, dk, anchor_tok, @intCast(cur_pos), last_tap_buf, @intCast(k_cur), true, d_buf[0..k_cur], null, null, null, null);

            cand_toks[0] = anchor_tok;
            for (0..k_cur) |ci| cand_toks[ci + 1] = d_buf[ci];

            try snap.save(&target);
            try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, cur_pos, cand_toks[0 .. k_cur + 1], ver_logits[0 .. (k_cur + 1) * VOCAB_SIZE], ver_taps[0 .. (k_cur + 1) * NUM_TAPS * H]);
            const vres = verifyGreedy(d_buf[0..k_cur], ver_logits[0 .. (k_cur + 1) * VOCAB_SIZE], VOCAB_SIZE);
            if (vres.n_accepted < k_cur) {
                try snap.restore(&target);
                try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, cur_pos, cand_toks[0 .. vres.n_accepted + 1], ver_logits[0 .. (vres.n_accepted + 1) * VOCAB_SIZE], ver_taps[0 .. (vres.n_accepted + 1) * NUM_TAPS * H]);
            }

            spec_toks[emitted] = anchor_tok;
            emitted += 1;
            for (0..vres.n_accepted) |ai| {
                if (emitted < n_gen) {
                    spec_toks[emitted] = d_buf[ai];
                    emitted += 1;
                }
            }
            if (emitted < n_gen) {
                for (0 .. vres.n_accepted + 1) |ci| c_pos_buf[ci] = @intCast(cur_pos + ci);
                try dm.precomputeContextKv(q, sig, dk, ver_taps[0 .. (vres.n_accepted + 1) * NUM_TAPS * H], c_pos_buf[0 .. vres.n_accepted + 1], 0);
                @memcpy(last_tap_buf, ver_taps[vres.n_accepted * NUM_TAPS * H ..][0 .. NUM_TAPS * H]);
                anchor_tok = vres.bonus_or_fix_tok;
            }
        }

        var exact: usize = 0;
        for (0..n_gen) |i| {
            if (spec_toks[i] == ref_toks[i]) exact += 1;
        }
        if (exact != n_gen) {
            try out.print("FAIL dspark_closed_loop_parity: {d}/{d} exact\n", .{ exact, n_gen });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] dspark_closed_loop_parity (lossless greedy, 48v target + DSpark K=4): {d}/{d} exact tokens (0 divergence)\n", .{
            exact, n_gen,
        });
        try out.flush();
    }

    // -----------------------------------------------------------------------
    // Gate 3: Real Inkling-2-Mini Shape DSpark Latency Benchmark (V=200058 & 32K Hot Vocab)
    // -----------------------------------------------------------------------
    {
        const real_vocab: u32 = 200_058;
        var hot_vocab_ids: []u32 = undefined;
        var hot_vocab_label: []const u8 = "synthetic_32768";
        if (draft_vocab_path) |dvp| {
            hot_vocab_ids = try loadNpyInt32File(allocator, io, dvp);
            hot_vocab_label = "npy_32768";
        } else {
            hot_vocab_ids = try allocator.alloc(u32, 32768);
            for (hot_vocab_ids, 0..) |*dst, i| dst.* = @intCast((i * 6) % real_vocab);
        }
        defer allocator.free(hot_vocab_ids);

        const real_cfg = DsparkModelConfig{
            .hidden_size = H,
            .intermediate_size = abi.HIX2_DSPARK_INTER,
            .vocab_rows = real_vocab,
            .max_seq_len = 131_200,
            .max_reqs = 1,
        };
        var dm_real = try DsparkModel.init(allocator, device, mem_kind, real_cfg, null, 3584);
        defer dm_real.deinit();
        try dm_real.attachHotVocab(hot_vocab_ids);

        const tap0 = try allocator.alloc(u16, NUM_TAPS * H);
        defer allocator.free(tap0);
        fillDetF16(tap0, SEED_BASE + 9700, 0.3);

        const Cases = [_]struct { ctx: u32, k: u32, hot: bool, vlabel: []const u8 }{
            .{ .ctx = 2048, .k = 2, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 2048, .k = 4, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 2048, .k = 7, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 16384, .k = 2, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 16384, .k = 7, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 131072, .k = 2, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 131072, .k = 7, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 2048, .k = 2, .hot = false, .vlabel = "full_200058" },
            .{ .ctx = 2048, .k = 7, .hot = false, .vlabel = "full_200058" },
        };

        const warmup: usize = 3;
        const iters: usize = 10;
        var out_toks: [8]u32 = undefined;
        var tot_ns: [10]i64 = undefined;
        var bb_ns: [10]i64 = undefined;
        var hd_ns: [10]i64 = undefined;

        for (Cases) |cs| {
            for (0..(warmup + iters)) |it| {
                var bn: i64 = 0;
                var hn: i64 = 0;
                const t0 = decode.nowNs();
                try dm_real.runDraftStep(q, sig, dk, 42, cs.ctx, tap0, cs.k, cs.hot, out_toks[0..cs.k], null, null, &bn, &hn);
                const dt: i64 = @intCast(decode.nowNs() - t0);
                if (it >= warmup) {
                    tot_ns[it - warmup] = dt;
                    bb_ns[it - warmup] = bn;
                    hd_ns[it - warmup] = hn;
                }
            }
            std.mem.sort(i64, &tot_ns, {}, std.sort.asc(i64));
            std.mem.sort(i64, &bb_ns, {}, std.sort.asc(i64));
            std.mem.sort(i64, &hd_ns, {}, std.sort.asc(i64));
            const min_ms = @as(f64, @floatFromInt(tot_ns[0])) / 1.0e6;
            const p50_ms = @as(f64, @floatFromInt(tot_ns[iters / 2])) / 1.0e6;
            const p99_ms = @as(f64, @floatFromInt(tot_ns[iters - 1])) / 1.0e6;
            const bb_p50 = @as(f64, @floatFromInt(bb_ns[iters / 2])) / 1.0e6;
            const hd_p50 = @as(f64, @floatFromInt(hd_ns[iters / 2])) / 1.0e6;
            try out.print("[DSPARK_BENCH] vocab={s} ctx={d} K={d} min_ms={d:.3} p50_ms={d:.3} p99_ms={d:.3} (backbone_p50={d:.3} ms, markov_head_p50={d:.3} ms)\n", .{
                cs.vlabel, cs.ctx, cs.k, min_ms, p50_ms, p99_ms, bb_p50, hd_p50,
            });
            try out.flush();
        }
    }
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "dspark ABI struct sizes match C header" {
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(abi.Hix2DsparkMixRmsArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(abi.Hix2DsparkEmbedBlockArgs));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2DsparkAddRmsNormArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(abi.Hix2DsparkSiluMulArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(abi.Hix2DsparkLinearArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(abi.Hix2DsparkQkvPrepArgs));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(abi.Hix2DsparkAttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(abi.Hix2DsparkAttnCombineArgs));
    try std.testing.expectEqual(@as(usize, 88), @sizeOf(abi.Hix2DsparkMarkovStepArgs));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(abi.Hix2DsparkHeadLogitsArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(abi.Hix2DsparkArgmaxArgs));
}

test "dspark npy int32 loader" {
    const hdr = "{'descr': '<i4', 'fortran_order': False, 'shape': (4,), }       \n";
    var buf: [10 + hdr.len + 16]u8 = undefined;
    @memcpy(buf[0..6], "\x93NUMPY");
    buf[6] = 1;
    buf[7] = 0;
    std.mem.writeInt(u16, buf[8..10], @intCast(hdr.len), .little);
    @memcpy(buf[10 .. 10 + hdr.len], hdr);
    const ids = [_]i32{ 0, 42, 199999, 200057 };
    for (ids, 0..) |id, i| {
        std.mem.writeInt(i32, buf[10 + hdr.len + i * 4 ..][0..4], id, .little);
    }
    const parsed = try parseNpyInt32Bytes(std.testing.allocator, &buf);
    defer std.testing.allocator.free(parsed);
    try std.testing.expectEqualSlices(u32, &.{ 0, 42, 199999, 200057 }, parsed);
}

test "dspark lossless verifyGreedy" {
    const V: usize = 4;
    const draft = [_]u32{ 1, 3, 2 };
    const logits = [_]f32{
        0.1, 2.0, 0.2, 0.3, // argmax 1 (accept)
        0.1, 0.2, 0.3, 4.0, // argmax 3 (accept)
        5.0, 0.2, 0.1, 0.3, // argmax 0 (reject draft 2 -> fix 0)
        0.1, 0.2, 9.0, 0.3, // bonus ignored because step 2 rejected
    };
    const r = verifyGreedy(&draft, &logits, V);
    try std.testing.expectEqual(@as(usize, 2), r.n_accepted);
    try std.testing.expectEqual(@as(u32, 0), r.bonus_or_fix_tok);
}

test "dspark lossless verifyStochastic preserves target distribution" {
    const V: usize = 8;
    const target_row = [_]f32{ 2.1, 1.4, 0.3, -0.5, 0.9, 1.7, -1.2, 0.0 };
    const draft_row = [_]f32{ 0.5, 2.4, 1.5, 0.2, -0.4, 0.7, 0.1, -0.3 };

    var target_probs: [V]f64 = undefined;
    var draft_probs: [V]f64 = undefined;
    softmaxTempF64(&target_row, 1.0, &target_probs);
    softmaxTempF64(&draft_row, 1.0, &draft_probs);

    var target_2rows: [2 * V]f32 = undefined;
    @memcpy(target_2rows[0..V], &target_row);
    @memcpy(target_2rows[V .. 2 * V], &target_row);

    var counts: [V]usize = std.mem.zeroes([V]usize);
    const trials: usize = 100_000;
    var rng: u64 = 0x123456789ABCDEF0;
    for (0..trials) |_| {
        const dt = sampleCategorical(&draft_probs, &rng);
        const draft = [_]u32{dt};
        const res = try verifyStochastic(std.testing.allocator, &draft, &draft_row, &target_2rows, V, 1.0, &rng);
        const final_tok = if (res.n_accepted == 1) dt else res.bonus_or_fix_tok;
        counts[final_tok] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(trials));
        tvd += 0.5 * @abs(emp - target_probs[v]);
    }
    try std.testing.expect(tvd < 0.01);
}

test "dspark AdaptiveDsparkSchedule policy" {
    var sched = AdaptiveDsparkSchedule{};
    try std.testing.expectEqual(@as(u32, 5), sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 3), sched.selectK(2));
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(4));
    for (0..30) |_| sched.observe(7, 7);
    try std.testing.expectEqual(@as(u32, 7), sched.selectK(1));
    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
}

test "dspark verifyStochasticFiltered with hot-vocab expansion, softcap, and top-k/top-p" {
    const V: usize = 8;
    const hot_ids = [_]u32{ 1, 3, 5, 7 };
    const draft_raw_f32 = [_]f32{ 3.0, 2.0, 1.0, -0.5 };
    var draft_f16: [4]u16 = undefined;
    for (draft_raw_f32, 0..) |v, i| draft_f16[i] = @bitCast(@as(f16, @floatCast(v)));

    // Target raw logits before softcap: token 3 highest, token 1 close
    const target_raw = [_]f32{ -4.0, 2.8, -5.0, 3.2, -3.0, 1.1, -6.0, -0.4 };
    var target_2rows: [2 * V]f32 = undefined;
    @memcpy(target_2rows[0..V], &target_raw);
    @memcpy(target_2rows[V .. 2 * V], &target_raw);

    var rng: u64 = 0xCAFE_BABE_1234_5678;
    const draft = [_]u32{3};
    const res = try verifyStochasticFiltered(
        std.testing.allocator,
        &draft,
        &draft_f16,
        &hot_ids,
        &target_2rows,
        V,
        SOFTCAP,
        0.7,
        3,
        0.9,
        &rng,
    );
    try std.testing.expect(res.n_accepted <= 1);
    try std.testing.expect(res.bonus_or_fix_tok < V);
}

pub const DraftVocabSource = enum {
    none,
    npy_file,
    embedded_pack,
    computed_from_markov_w1,

    pub fn label(self: DraftVocabSource) []const u8 {
        return switch (self) {
            .none => "full",
            .npy_file => "npy",
            .embedded_pack => "embedded",
            .computed_from_markov_w1 => "auto-w1",
        };
    }
};

pub const DraftVocabResolution = struct {
    ids: ?[]u32,
    source: DraftVocabSource,
};

/// Resolves the DSpark hot-vocab token subset in priority order:
/// 1) explicit `--draft-vocab full|none` -> disabled (`null`),
/// 2) explicit `--draft-vocab path.npy`,
/// 3) embedded `mtp.draft_vocab_ids` in `.hix2pack`,
/// 4) automatic ranking from `mtp.w1` in legacy `.hix2pack` files.
pub fn resolveDraftVocabIds(
    allocator: std.mem.Allocator,
    io: std.Io,
    pack: *const hix2pack.Hix2PackStream,
    draft_vocab_path: ?[]const u8,
    vocab_size: u32,
) !DraftVocabResolution {
    if (draft_vocab_path) |dvp| {
        if (std.ascii.eqlIgnoreCase(dvp, "full") or std.ascii.eqlIgnoreCase(dvp, "none")) {
            return .{ .ids = null, .source = .none };
        }
        return .{
            .ids = try loadNpyInt32File(allocator, io, dvp),
            .source = .npy_file,
        };
    }

    if (pack.getEntry("mtp.draft_vocab_ids")) |e| {
        if (e.dtype == .u32 and e.byte_len >= 4 and (e.byte_len % 4) == 0) {
            const ids = try allocator.alloc(u32, @intCast(e.byte_len / 4));
            errdefer allocator.free(ids);
            try pack.readEntryInto(e, std.mem.sliceAsBytes(ids));
            return .{ .ids = ids, .source = .embedded_pack };
        }
    }

    if (pack.getEntry("mtp.w1")) |e| {
        if (e.dtype == .f16 and e.ndim >= 2 and e.shape[1] > 0 and (e.byte_len % 2) == 0) {
            const w1_u16 = try allocator.alloc(u16, @intCast(e.byte_len / 2));
            defer allocator.free(w1_u16);
            try pack.readEntryInto(e, std.mem.sliceAsBytes(w1_u16));
            const eff_vocab: u32 = if (vocab_size > 0) vocab_size else @intCast(e.shape[0]);
            const ids = try hix2pack.computeHotVocabIdsFromMarkovW1(
                allocator,
                w1_u16,
                @intCast(e.shape[1]),
                eff_vocab,
                hix2pack.DEFAULT_DRAFT_VOCAB_SIZE,
            );
            return .{ .ids = ids, .source = .computed_from_markov_w1 };
        }
    }

    return .{ .ids = null, .source = .none };
}

test "resolveDraftVocabIds prefers embedded entry then w1 fallback then explicit full" {
    const allocator = std.testing.allocator;
    const path = "/tmp/hix2_test_resolve_draft_vocab.hix2pack";
    defer _ = std.os.linux.unlink(path);

    const w1_vals = [_]f16{
        0.1, 0.1, // 0
        2.0, 0.0, // 1
        0.2, 0.0, // 2
        3.0, 0.0, // 3
    };
    var w1_bits: [w1_vals.len]u16 = undefined;
    for (w1_vals, 0..) |v, i| w1_bits[i] = @bitCast(v);
    const emb_ids = [_]u32{ 0, 2 };

    const meta = hix2pack.ModelMeta{ .vocab_size = 4 };
    const items = [_]hix2pack.PackWriteItem{
        .{ .name = "mtp.w1", .dtype = .f16, .shape = &.{ 4, 2 }, .data = std.mem.sliceAsBytes(&w1_bits) },
        .{ .name = "mtp.draft_vocab_ids", .dtype = .u32, .shape = &.{2}, .data = std.mem.sliceAsBytes(&emb_ids) },
    };
    _ = try hix2pack.writePackFile(allocator, path, meta, &items);

    var stream = try hix2pack.Hix2PackStream.open(allocator, path, false, false);
    defer stream.deinit();

    const r1 = try resolveDraftVocabIds(allocator, std.testing.io, &stream, null, 4);
    defer if (r1.ids) |x| allocator.free(x);
    try std.testing.expectEqual(DraftVocabSource.embedded_pack, r1.source);
    try std.testing.expectEqualSlices(u32, &emb_ids, r1.ids.?);

    const r2 = try resolveDraftVocabIds(allocator, std.testing.io, &stream, "full", 4);
    try std.testing.expectEqual(DraftVocabSource.none, r2.source);
    try std.testing.expect(r2.ids == null);

    // Legacy pack fallback: mtp.w1 only (no embedded mtp.draft_vocab_ids).
    const legacy_path = "/tmp/hix2_test_resolve_draft_vocab_legacy.hix2pack";
    defer _ = std.os.linux.unlink(legacy_path);
    const legacy_items = [_]hix2pack.PackWriteItem{
        .{ .name = "mtp.w1", .dtype = .f16, .shape = &.{ 4, 2 }, .data = std.mem.sliceAsBytes(&w1_bits) },
    };
    _ = try hix2pack.writePackFile(allocator, legacy_path, meta, &legacy_items);
    var legacy_stream = try hix2pack.Hix2PackStream.open(allocator, legacy_path, false, false);
    defer legacy_stream.deinit();

    const r3 = try resolveDraftVocabIds(allocator, std.testing.io, &legacy_stream, null, 4);
    defer if (r3.ids) |x| allocator.free(x);
    try std.testing.expectEqual(DraftVocabSource.computed_from_markov_w1, r3.source);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, r3.ids.?);
}
