//! DFly2.1 speculative drafter for Hy4.1-Flash-INT4 (KV-Share + Index-Share, 0 extra KV).
//!
//! Verified exact spec against `tencent/Hy4.1-flash-INT4/config.json`,
//! `Tencent/AngelSpec` `dfly21_hy_v4_1_flash_draft_config.json`, and
//! `vllm-project/vllm` `vllm/models/hy_v4/nvidia/dfly.py`:
//!   - 5 dense layers (`intermediate_size=9216`, FP8 `128x128`, NO iHC).
//!   - Draft layers 0..4 share KV + top-2048 indices with target sparse layers `[25, 29, 33, 37, 41]`.
//!   - Block size = 8 (1 anchor + 7 draft slots, `sample_from_anchor = true` -> 7 spec tokens/step).
//!   - `fuse012` adds `gate/gate1/gate2 * eh_proj(enorm(anchor) :: hnorm(prenorm_hidden))` to slots 0..2.
//!   - Private FP8 `128x128` `lm_head` + split hidden/embed INT4 `logit_correction` + `slot_scale[7]`
//!     + `confidence_head ([3072+128] -> 1)`.
//!   - Clean `--speculator none` bypass.

const std = @import("std");
const spec = @import("../../spec/spec.zig");
const util = @import("util");
const hy_cfg = @import("config.zig");
const hy_abi = @import("hix2_hy41_abi.zig");

pub const MAX_BLOCK_SIZE: usize = 8;
pub const MAX_SPEC_TOKENS: usize = 7;

pub const VerifyOutcome = struct {
    /// Number of draft tokens accepted strictly before the first mismatch (`0..n_draft`).
    accepted_count: u32,
    /// Total tokens to emit this step (`accepted_count + 1` bonus token).
    emit_count: u32,
    /// Tokens emitted in order: `[accepted drafts..., bonus token]`.
    emit_tokens: [MAX_BLOCK_SIZE]u32 = @splat(0),
    /// Token that seeds the next step's anchor.
    next_anchor: u32,
    /// Exact sequence position after committing accepted + bonus tokens.
    next_pos: u32,
};

pub const Dfly21Telemetry = struct {
    verify_steps: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    bonus_tokens: u64 = 0,
    disabled_steps: u64 = 0,

    pub fn acceptRate(self: Dfly21Telemetry) f64 {
        if (self.proposed_tokens == 0) return 0.0;
        return @as(f64, @floatFromInt(self.accepted_tokens)) / @as(f64, @floatFromInt(self.proposed_tokens));
    }

    pub fn meanTokensPerStep(self: Dfly21Telemetry) f64 {
        if (self.verify_steps == 0) return 0.0;
        const total = self.accepted_tokens + self.bonus_tokens;
        return @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(self.verify_steps));
    }
};

pub const Dfly21State = struct {
    enabled: bool = true,
    cfg: hy_cfg.Dfly21Config = .{},
    extra_kv_bytes: u64 = 0, // Guaranteed 0: reuses target sparse KV + index_k!
    confidence_threshold: f32 = 0.0,
    telemetry: Dfly21Telemetry = .{},

    pub fn init(cfg: hy_cfg.Dfly21Config, enabled: bool) Dfly21State {
        return .{
            .enabled = enabled,
            .cfg = cfg,
            .extra_kv_bytes = 0,
        };
    }

    /// Build the key list for draft layer `dl` at block slot `slot ∈ [0..block_size-1]`:
    /// `[target_topk(<=2048) || causal draft block positions (anchor_pos .. anchor_pos + slot)]`,
    /// padded with `-1` to `cfg.keyListCapacity()` (2176).
    pub fn buildKeyList(
        self: *const Dfly21State,
        target_topk: []const i32,
        anchor_pos: u32,
        slot: u32,
        out_indices: []i32,
    ) !usize {
        if (slot >= self.cfg.block_size) return error.InvalidDraftSlot;
        const cap = self.cfg.keyListCapacity();
        if (out_indices.len < cap) return error.KeyListBufferTooSmall;
        const n_ctx = @min(target_topk.len, @as(usize, self.cfg.target_index_topk));
        var w: usize = 0;
        for (0..n_ctx) |i| {
            out_indices[w] = target_topk[i];
            w += 1;
        }
        const block_len = slot + 1;
        for (0..block_len) |b| {
            if (w >= cap) break;
            const b_u32 = std.math.cast(u32, b) orelse return error.PositionOverflow;
            const pos_u32 = try std.math.add(u32, anchor_pos, b_u32);
            out_indices[w] = std.math.cast(i32, pos_u32) orelse return error.PositionOverflow;
            w += 1;
        }
        while (w < cap) : (w += 1) out_indices[w] = -1;
        return cap;
    }

    /// Return the paired target sparse layer index whose KV cache & indexer output draft layer `dl` aliases.
    pub fn targetKvLayer(self: *const Dfly21State, draft_layer_idx: usize) !u32 {
        if (draft_layer_idx >= self.cfg.num_hidden_layers) return error.InvalidDraftLayer;
        return self.cfg.target_kv_layers[draft_layer_idx];
    }

    /// Lossless greedy speculative verification over `[anchor, d0..d_{k-1}]`.
    /// `target_argmax` has length `n_draft + 1` (slot `i` predicts token after input `i`).
    pub fn verifyGreedy(
        self: *Dfly21State,
        pos_before_anchor: u32,
        draft_tokens: []const u32,
        target_argmax: []const u32,
    ) !VerifyOutcome {
        if (draft_tokens.len > self.cfg.specTokensPerStep() or draft_tokens.len > MAX_SPEC_TOKENS) {
            return error.TooManyDraftTokens;
        }
        if (target_argmax.len < draft_tokens.len + 1) return error.TargetArgmaxTooShort;

        const vr = spec.driver.verifyGreedyPreds(draft_tokens, target_argmax);
        const accepted: u32 = @intCast(vr.n_accepted);
        const emit_count: u32 = accepted + 1;
        var outcome = VerifyOutcome{
            .accepted_count = accepted,
            .emit_count = emit_count,
            .next_anchor = vr.bonus_or_fix_tok,
            .next_pos = pos_before_anchor + emit_count,
        };
        _ = spec.driver.copyEmittedTokens(draft_tokens, vr.n_accepted, vr.bonus_or_fix_tok, &outcome.emit_tokens);
        self.recordStep(draft_tokens.len, accepted);
        return outcome;
    }

    pub fn recordStep(self: *Dfly21State, proposed: usize, accepted: u32) void {
        self.telemetry.verify_steps += 1;
        self.telemetry.proposed_tokens += proposed;
        self.telemetry.accepted_tokens += accepted;
        self.telemetry.bonus_tokens += 1;
    }

    pub fn recordDisabledStep(self: *Dfly21State) void {
        self.telemetry.disabled_steps += 1;
    }

    /// Exact Leviathan/Chen rejection sampling step for a deterministic greedy draft token `draft_tok`
    /// under target sampling parameters `sp` (temperature, top_k, top_p, softcap).
    /// Returns `null` when `draft_tok` is accepted (with probability `p(draft_tok)`), or the exact
    /// residual-sampled replacement token (from `p(v) / (1 - p(draft_tok))` for `v != draft_tok`).
    pub fn verifySampledStep(
        logits: []const f32,
        draft_tok: u32,
        sp: util.sampling.SamplingParams,
        softcap: f32,
        u_accept: f64,
        u_resample: f64,
    ) !?u32 {
        const n = logits.len;
        if (n == 0) return null;
        if (util.sampling.isGreedy(sp)) {
            const top = util.sampling.argmaxRawLogits(logits).idx;
            return if (top == draft_tok) null else top;
        }
        const inv_t: f64 = 1.0 / @as(f64, sp.temperature);
        const use_top_p = (sp.top_p > 0.0 and sp.top_p < 1.0);
        const F32V = @Vector(8, f32);
        const neg_floor: F32V = @splat(-1.0e30);
        const inf_v: F32V = @splat(std.math.inf(f32));
        const max_v: f32 = blk_mx: {
            var mv: F32V = neg_floor;
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const vv: F32V = logits[i..][0..8].*;
                const valid = (vv == vv) & (@abs(vv) < inf_v);
                mv = @max(mv, @select(f32, valid, vv, neg_floor));
            }
            var mx: f32 = @reduce(.Max, mv);
            while (i < n) : (i += 1) {
                const raw = logits[i];
                const v = if (std.math.isFinite(raw)) raw else -1.0e30;
                if (v > mx) mx = v;
            }
            break :blk_mx mx;
        };
        const g_max: f64 = if (softcap > 0.0)
            @as(f64, softcap) * std.math.tanh(@as(f64, max_v) / @as(f64, softcap))
        else
            @as(f64, max_v);

        // Compute normalized filtered target distribution p(v) over surviving candidates.
        const Cand = struct { w: f64, i: u32 };
        var stack_cands: [2048]Cand = undefined;

        // Fast exact 8-wide SIMD-pruned path for top_k == 0 (skips exp() for all logits < g_max - 40*T).
        if (sp.top_k == 0) {
            const t_f64: f64 = @as(f64, sp.temperature);
            const tail_cut: f64 = g_max - 16.0 * t_f64;
            const zero_cut: f64 = g_max - 40.0 * t_f64;
            const fast_raw_cut: f32 = if (softcap == 0.0) @floatCast(zero_cut) else -1.0e30;
            const cut_v: F32V = @splat(fast_raw_cut);
            var tot_all: f64 = 0.0;
            var cands_sum: f64 = 0.0;
            var draft_w_fast: f64 = 0.0;
            var draft_in_cands: f64 = 0.0;
            var m_cand: usize = 0;
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const vv: F32V = logits[i..][0..8].*;
                const valid = (vv == vv) & (@abs(vv) < inf_v);
                const clean = @select(f32, valid, vv, neg_floor);
                if (softcap == 0.0 and !@reduce(.Or, clean >= cut_v)) continue;
                inline for (0..8) |lane| {
                    const v = clean[lane];
                    if (softcap != 0.0 or v >= fast_raw_cut) {
                        const idx = i + lane;
                        const sv: f64 = if (softcap > 0.0)
                            @as(f64, softcap) * std.math.tanh(@as(f64, v) / @as(f64, softcap))
                        else
                            @as(f64, v);
                        if (sv >= zero_cut) {
                            const w = @exp((sv - g_max) * inv_t);
                            tot_all += w;
                            if (idx == draft_tok) draft_w_fast = w;
                            if (sv >= tail_cut) {
                                if (m_cand < stack_cands.len) {
                                    stack_cands[m_cand] = .{ .w = w, .i = @intCast(idx) };
                                    cands_sum += w;
                                    if (idx == draft_tok) draft_in_cands = w;
                                }
                                m_cand += 1;
                            }
                        }
                    }
                }
            }
            while (i < n) : (i += 1) {
                const raw = logits[i];
                const v = if (std.math.isFinite(raw)) raw else -1.0e30;
                const sv: f64 = if (softcap > 0.0)
                    @as(f64, softcap) * std.math.tanh(@as(f64, v) / @as(f64, softcap))
                else
                    @as(f64, v);
                if (sv < zero_cut) continue;
                const w = @exp((sv - g_max) * inv_t);
                tot_all += w;
                if (i == draft_tok) draft_w_fast = w;
                if (sv >= tail_cut) {
                    if (m_cand < stack_cands.len) {
                        stack_cands[m_cand] = .{ .w = w, .i = @intCast(i) };
                        cands_sum += w;
                        if (i == draft_tok) draft_in_cands = w;
                    }
                    m_cand += 1;
                }
            }
            if (tot_all > 0.0) {
                if (!use_top_p) {
                    const p_draft = draft_w_fast / tot_all;
                    const ua = std.math.clamp(u_accept, @as(f64, 0.0), @as(f64, 0.99999994));
                    if (ua < p_draft) return null;
                    const rem_w = tot_all - draft_w_fast;
                    if (!(rem_w > 0.0)) return null;
                    const ur = std.math.clamp(u_resample, @as(f64, 0.0), @as(f64, 0.99999994));
                    const tgt = ur * rem_w;
                    if (m_cand <= stack_cands.len and tgt < (cands_sum - draft_in_cands)) {
                        var cdf: f64 = 0.0;
                        var fallback: u32 = draft_tok;
                        for (stack_cands[0..m_cand]) |cd| {
                            if (cd.i == draft_tok) continue;
                            fallback = cd.i;
                            cdf += cd.w;
                            if (cdf > tgt) return cd.i;
                        }
                        return fallback;
                    }
                    var cdf: f64 = 0.0;
                    var fallback: u32 = draft_tok;
                    for (logits, 0..) |raw, idx| {
                        if (idx == draft_tok) continue;
                        const v = if (std.math.isFinite(raw)) raw else -1.0e30;
                        const sv: f64 = if (softcap > 0.0)
                            @as(f64, softcap) * std.math.tanh(@as(f64, v) / @as(f64, softcap))
                        else
                            @as(f64, v);
                        if (sv < zero_cut) continue;
                        fallback = @intCast(idx);
                        cdf += @exp((sv - g_max) * inv_t);
                        if (cdf > tgt) return @intCast(idx);
                    }
                    return fallback;
                }
                // Exact top-p prefix proof: every excluded element has strictly smaller weight than
                // every element in stack_cands, so if cands_sum >= top_p * tot_all, the top-p cutoff
                // lies strictly within stack_cands[0..m_cand].
                if (m_cand > 0 and m_cand <= stack_cands.len and cands_sum >= @as(f64, sp.top_p) * tot_all) {
                    std.mem.sort(Cand, stack_cands[0..m_cand], {}, struct {
                        fn lessThan(_: void, x: Cand, y: Cand) bool {
                            return x.w > y.w or (x.w == y.w and x.i < y.i);
                        }
                    }.lessThan);
                    const target = @as(f64, sp.top_p) * tot_all;
                    var psum: f64 = 0.0;
                    var pe: usize = 0;
                    var dw: f64 = 0.0;
                    while (pe < m_cand) {
                        const cd = stack_cands[pe];
                        psum += cd.w;
                        if (cd.i == draft_tok) dw = cd.w;
                        pe += 1;
                        if (psum >= target) break;
                    }
                    const p_draft = dw / psum;
                    const ua = std.math.clamp(u_accept, @as(f64, 0.0), @as(f64, 0.99999994));
                    if (ua < p_draft) return null;
                    const rem_w = psum - dw;
                    if (!(rem_w > 0.0)) return null;
                    const ur = std.math.clamp(u_resample, @as(f64, 0.0), @as(f64, 0.99999994));
                    const tgt = ur * rem_w;
                    var cdf: f64 = 0.0;
                    var fallback: u32 = draft_tok;
                    for (stack_cands[0..pe]) |cd| {
                        if (cd.i == draft_tok) continue;
                        fallback = cd.i;
                        cdf += cd.w;
                        if (cdf > tgt) return cd.i;
                    }
                    return fallback;
                }
            }
        }

        const raw_thr: f32 = if (sp.top_k > 0 and sp.top_k < n)
            util.sampling.radixSelectTopKRaw(logits, sp.top_k)
        else
            -1.0e31;
        const use_heap = (sp.top_k == 0 or sp.top_k > stack_cands.len);
        const alloc = std.heap.page_allocator;
        const buf: []Cand = if (use_heap) try alloc.alloc(Cand, n) else &stack_cands;
        defer if (use_heap) alloc.free(buf);

        var m: usize = 0;
        var tot_k: f64 = 0.0;
        for (logits, 0..) |raw, idx| {
            const v = if (std.math.isFinite(raw)) raw else -1.0e30;
            if (v < raw_thr) continue;
            if (m >= buf.len) break;
            const sv: f64 = if (softcap > 0.0)
                @as(f64, softcap) * std.math.tanh(@as(f64, v) / @as(f64, softcap))
            else
                @as(f64, v);
            const w = @exp((sv - g_max) * inv_t);
            buf[m] = .{ .w = w, .i = @intCast(idx) };
            tot_k += w;
            m += 1;
        }
        if (m == 0 or !(tot_k > 0.0)) {
            const top = util.sampling.argmaxRawLogits(logits).idx;
            return if (top == draft_tok) null else top;
        }
        var end_m = m;
        var tot_f = tot_k;
        if (use_top_p or (sp.top_k > 0 and m > sp.top_k)) {
            std.mem.sort(Cand, buf[0..m], {}, struct {
                fn lessThan(_: void, x: Cand, y: Cand) bool {
                    return x.w > y.w or (x.w == y.w and x.i < y.i);
                }
            }.lessThan);
            if (sp.top_k > 0 and m > sp.top_k) {
                end_m = sp.top_k;
                tot_k = 0.0;
                for (buf[0..end_m]) |cd| tot_k += cd.w;
                tot_f = tot_k;
            }
            if (use_top_p and tot_k > 0.0) {
                const target = @as(f64, sp.top_p) * tot_k;
                var psum: f64 = 0.0;
                var pe: usize = 0;
                while (pe < end_m) {
                    psum += buf[pe].w;
                    pe += 1;
                    if (psum >= target) break;
                }
                end_m = pe;
                tot_f = psum;
            }
        }
        if (end_m == 0 or !(tot_f > 0.0)) {
            const top = util.sampling.argmaxRawLogits(logits).idx;
            return if (top == draft_tok) null else top;
        }

        // Probability assigned to draft_tok by filtered target distribution p.
        var draft_w: f64 = 0.0;
        for (buf[0..end_m]) |cd| {
            if (cd.i == draft_tok) {
                draft_w = cd.w;
                break;
            }
        }
        const p_draft = draft_w / tot_f;
        const ua = std.math.clamp(u_accept, @as(f64, 0.0), @as(f64, 0.99999994));
        if (ua < p_draft) return null; // Accept draft_tok.

        // Reject: resample from residual p_res(v) = p(v) / (1 - p(draft_tok)) for v != draft_tok.
        const rem_w = tot_f - draft_w;
        if (!(rem_w > 0.0)) return null; // Degenerate: draft_tok holds 100% mass.
        const ur = std.math.clamp(u_resample, @as(f64, 0.0), @as(f64, 0.99999994));
        const tgt = ur * rem_w;
        var cdf: f64 = 0.0;
        var fallback: u32 = draft_tok;
        for (buf[0..end_m]) |cd| {
            if (cd.i == draft_tok) continue;
            fallback = cd.i;
            cdf += cd.w;
            if (cdf > tgt) return cd.i;
        }
        return fallback;
    }

    /// Adaptive early stop when `sigmoid(confidence_logit) < threshold`.
    pub fn shouldAcceptConfidence(self: *const Dfly21State, confidence_logit: f32) bool {
        if (self.confidence_threshold <= 0.0) return true;
        const prob = 1.0 / (1.0 + @exp(-confidence_logit));
        return prob >= self.confidence_threshold;
    }
};

/// Build `Hix2Hy41Fp8B128Args` for batched TP vocab-slice DFly2.1 private LM head
/// with explicit `out_stride` (full `vocab_size`) so multi-token slices never collide.
pub fn makeDflyLmHeadArgs(
    w_e4m3_va: u64,
    w_scale_bf16_va: u64,
    x_va: u64,
    out_va: u64,
    m_tokens: u32,
    local_vocab_count: u32,
    k_in: u32,
    local_vocab_start: u32,
    full_vocab_stride: u32,
    out_is_f32: bool,
    x_is_bf16: bool,
) hy_abi.Hix2Hy41Fp8B128Args {
    return .{
        .w_e4m3_va = w_e4m3_va,
        .w_scale_bf16_va = w_scale_bf16_va,
        .x_f16_va = x_va,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .n_out = local_vocab_count,
        .k_in = k_in,
        .out_row_offset = local_vocab_start,
        .out_is_f32 = @intFromBool(out_is_f32),
        .x_is_bf16 = @intFromBool(x_is_bf16),
        .out_stride = full_vocab_stride,
        .pad = 0,
    };
}

/// Build `Hix2Hy41DflyLcArgs` for batched TP vocab-slice `logit_correction.out_proj`
/// with explicit `out_stride` (full `vocab_size`).
pub fn makeDflyLcLogitArgs(
    w_packed_va: u64,
    w_scale_bf16_va: u64,
    slot_scale_va: u64,
    low_va: u64,
    logits_va: u64,
    batch_size: u32,
    local_vocab_count: u32,
    rank: u32,
    slot_id: u32,
    local_vocab_start: u32,
    full_vocab_stride: u32,
) hy_abi.Hix2Hy41DflyLcArgs {
    return .{
        .h_va = 0,
        .e_va = 0,
        .w_packed_va = w_packed_va,
        .w_scale_bf16_va = w_scale_bf16_va,
        .slot_scale_va = slot_scale_va,
        .low_va = low_va,
        .logits_va = logits_va,
        .batch_size = batch_size,
        .in_dim = rank,
        .out_dim = local_vocab_count,
        .rank = rank,
        .slot_id = slot_id,
        .out_row_offset = local_vocab_start,
        .out_stride = full_vocab_stride,
        .pad = 0,
    };
}

/// Pure-CPU reference for `fuse012` (adds `gate[s] * fused` to slots 0, 1, 2 only).
pub fn fuse012Ref(
    blocks: []f32,
    block_size: usize,
    hidden: usize,
    fused: []const f32,
    gate0: []const f32,
    gate1: []const f32,
    gate2: []const f32,
) void {
    const gates = [3][]const f32{ gate0, gate1, gate2 };
    const n_slots = @min(block_size, 3);
    for (0..n_slots) |s| {
        const off = s * hidden;
        for (0..hidden) |d| {
            blocks[off + d] += gates[s][d] * fused[d];
        }
    }
}

/// Pure-CPU reference for `logit_correction` low-rank delta with `slot_scale[slot]`.
pub fn applyLogitCorrectionSlotRef(
    base_logits: []f32,
    low_rank: []const f32,
    out_proj: []const f32, // [vocab, rank]
    slot_scale: f32,
) void {
    const rank = low_rank.len;
    for (base_logits, 0..) |*l, v| {
        var acc: f32 = 0.0;
        const row = out_proj[v * rank .. (v + 1) * rank];
        for (0..rank) |r| acc += row[r] * low_rank[r];
        l.* += acc * slot_scale;
    }
}

test "verifySampledStep preserves exact target marginal distribution" {
    const logits = [_]f32{ 2.0, 1.0, 0.5, -0.5 };
    const sp = util.sampling.SamplingParams{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 };
    var exact_p: [4]f64 = undefined;
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        exact_p[i] = @exp(@as(f64, v));
        sum += exact_p[i];
    }
    for (&exact_p) |*p| p.* /= sum;

    // Integrate on a dense 2D stratified grid over (u_accept, u_resample) in [0, 1)^2.
    const n_grid: usize = 200;
    const draft_tok: u32 = 1; // intentionally non-argmax draft
    var counts: [4]u64 = @splat(0);
    for (0..n_grid) |ia| {
        const ua = (@as(f64, @floatFromInt(ia)) + 0.5) / @as(f64, @floatFromInt(n_grid));
        for (0..n_grid) |ir| {
            const ur = (@as(f64, @floatFromInt(ir)) + 0.5) / @as(f64, @floatFromInt(n_grid));
            const picked = (try Dfly21State.verifySampledStep(&logits, draft_tok, sp, 0.0, ua, ur)) orelse draft_tok;
            counts[picked] += 1;
        }
    }
    const total: f64 = @floatFromInt(n_grid * n_grid);
    for (0..4) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / total;
        try std.testing.expectApproxEqAbs(exact_p[i], emp, 0.01);
    }
}

test "verifySampledStep pruned top_p=0.95 temp=0.6 matches exact distribution" {
    var logits: [4096]f32 = @splat(-12.0);
    logits[0] = 3.0;
    logits[1] = 2.4;
    logits[2] = 2.0;
    logits[3] = 1.6;
    logits[4] = 1.2;
    logits[5] = 0.5;
    const sp = util.sampling.SamplingParams{ .temperature = 0.6, .top_p = 0.95, .top_k = 0 };
    const inv_t: f64 = 1.0 / 0.6;
    var exact_w: [6]f64 = undefined;
    var tot: f64 = 0.0;
    for (0..6) |i| {
        exact_w[i] = @exp((@as(f64, logits[i]) - 3.0) * inv_t);
        tot += exact_w[i];
    }
    var tail_w: f64 = 0.0;
    for (6..logits.len) |i| tail_w += @exp((@as(f64, logits[i]) - 3.0) * inv_t);
    tot += tail_w;
    var psum: f64 = 0.0;
    var pe: usize = 0;
    while (pe < 6) {
        psum += exact_w[pe];
        pe += 1;
        if (psum >= 0.95 * tot) break;
    }
    var exact_p: [6]f64 = @splat(0.0);
    for (0..pe) |i| exact_p[i] = exact_w[i] / psum;

    const n_grid: usize = 200;
    const draft_tok: u32 = 2; // non-argmax surviving token
    var counts: [6]u64 = @splat(0);
    for (0..n_grid) |ia| {
        const ua = (@as(f64, @floatFromInt(ia)) + 0.5) / @as(f64, @floatFromInt(n_grid));
        for (0..n_grid) |ir| {
            const ur = (@as(f64, @floatFromInt(ir)) + 0.5) / @as(f64, @floatFromInt(n_grid));
            const picked = (try Dfly21State.verifySampledStep(&logits, draft_tok, sp, 0.0, ua, ur)) orelse draft_tok;
            try std.testing.expect(picked < 6);
            counts[picked] += 1;
        }
    }
    const total: f64 = @floatFromInt(n_grid * n_grid);
    for (0..6) |i| {
        const emp = @as(f64, @floatFromInt(counts[i])) / total;
        try std.testing.expectApproxEqAbs(exact_p[i], emp, 0.01);
    }
}
