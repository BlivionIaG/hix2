const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const model_config = @import("../../loader/model_config.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const dense_gemm = @import("../dense_gemm.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");
const forward = @import("forward.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;

pub const MAX_MTP_DRAFT: usize = 4;
pub const MAX_VERIFY_ROWS: usize = MAX_MTP_DRAFT + 1;
const AUX_DESC_SLOTS: usize = 8;

pub const MtpSlotState = struct {
    synced_pos: usize = 0,
    next_draft_valid: bool = false,
    first_draft_tok: u32 = 0,
    last_req_id: u64 = 0,
    sched: spec.AdaptiveSpecSchedule = .{
        .max_draft = 1,
        .ema_accept = 0.70,
        .initial_ema = 0.70,
        .decay = 0.85,
        .min_ema = 0.35,
        .cooldown_interval = 32,
        .probe_k = 1,
    },

    pub fn reset(self: *MtpSlotState) void {
        self.synced_pos = 0;
        self.next_draft_valid = false;
        self.first_draft_tok = 0;
    }
};

pub const MtpRankRuntime = struct {
    arena: arena_mod.VramArena,
    norm_emb: arena_mod.VramSlice,
    norm_hid: arena_mod.VramSlice,
    fc_emb_out: arena_mod.VramSlice,
    fc_hid_out: arena_mod.VramSlice,
    last_s_mtp: arena_mod.VramSlice,
    target_s_stage: arena_mod.VramSlice,
    sh_up_tmp: arena_mod.VramSlice,
    verify_final_h: arena_mod.VramSlice,
    verify_logits: arena_mod.VramSlice,
    verify_preds: arena_mod.VramSlice,
    verify_tp_val: arena_mod.VramSlice,
    verify_tp_idx: arena_mod.VramSlice,
    verify_argmax_val: arena_mod.VramSlice,
    verify_argmax_idx: arena_mod.VramSlice,
    kv_pager: KvPagerMod.KvPager,
    idx_k_ring: []arena_mod.VramSlice,
    idx_ring_save: []arena_mod.VramSlice,
    idx_k_comp: []arena_mod.VramSlice,
    snap_pool: arena_mod.VramSlice,
    snap_descs_buf: hal.GpuBuf,
    snap_descs_host: []abi.Hix2BatchCopyDesc,
    aux_descs_buf: hal.GpuBuf,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        cfg: types.Qwen4EngineConfig,
        mc: *const model_config.ModelConfig,
        sh: types.Qwen4ShardingPlan,
        ref_slot: *const types.Qwen4SeqSlot,
    ) !MtpRankRuntime {
        const H: usize = @intCast(mc.hidden_size);
        const HC: usize = @intCast(mc.hc_count);
        const HCH: usize = HC * H;
        const D: usize = @intCast(mc.head_dim);
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const i_d: usize = @intCast(mc.indexer_head_dim);
        const max_chunk: usize = @max(@as(usize, MAX_VERIFY_ROWS), @as(usize, cfg.max_chunk));
        const max_slots: usize = @max(@as(usize, 1), cfg.max_active_seqs);
        const max_seq: usize = @intCast(cfg.max_seq_len);
        const num_blks_per_seq: usize = (max_seq + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE + 2;
        const kv_blocks: usize = max_slots * num_blks_per_seq;
        const qsa_specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};

        const kv_arena_bytes = KvPagerMod.KvPager.requiredArenaBytes(
            cfg.kv_mode,
            &qsa_specs,
            max_slots,
            kv_blocks,
            max_seq,
            sh.h_kv_local,
            D,
        );
        const ring_sz = i_comp * i_d * 2;
        const comp_sz = (max_seq / i_comp + 2) * i_d * 2;

        var fixed_snap_stride: usize = 0;
        var max_snap_descs: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            ref_slot.ple_conv_state,
            ref_slot.gdn_conv_state,
            ref_slot.gdn_rec_state,
            ref_slot.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) max_snap_descs += 1;
                fixed_snap_stride += std.mem.alignForward(usize, s.size, 256);
            }
        }

        const sz_norm_emb = max_chunk * H * 2;
        const sz_norm_hid = max_chunk * HCH * 2;
        const sz_fc_emb = max_chunk * H * 2;
        const sz_fc_hid = max_chunk * HCH * 2;
        const sz_last_s = max_slots * HCH * 2;
        const sz_stage = max_chunk * HCH * 2;
        const sz_sh_up = max_chunk * @as(usize, sh.sh_inter_local) * 2;
        const sz_vfh = MAX_VERIFY_ROWS * H * 2;
        const sz_vlogits = MAX_VERIFY_ROWS * @as(usize, sh.vocab_local) * 4;
        const sz_vpreds = MAX_VERIFY_ROWS * 4;
        const sz_vargmax = MAX_VERIFY_ROWS * 64 * 4;

        var arena_bytes: usize = 64 * 1024 + kv_arena_bytes +
            std.mem.alignForward(usize, fixed_snap_stride, 256) + 256;
        const slices_sz = [_]usize{
            sz_norm_emb,
            sz_norm_hid,
            sz_fc_emb,
            sz_fc_hid,
            sz_last_s,
            sz_stage,
            sz_sh_up,
            sz_vfh,
            sz_vlogits,
            sz_vpreds,
            sz_vpreds,
            sz_vpreds,
            sz_vargmax,
            sz_vargmax,
        };
        for (slices_sz) |sz| arena_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
        arena_bytes += max_slots * (std.mem.alignForward(usize, ring_sz, 256) * 2 + std.mem.alignForward(usize, comp_sz, 256) + 1024);

        var arena = try arena_mod.VramArena.init(device, dev_idx, arena_bytes, mem_kind);
        errdefer arena.deinit(device);

        const norm_emb = try arena.alloc(@max(sz_norm_emb, 64), 256);
        const norm_hid = try arena.alloc(@max(sz_norm_hid, 64), 256);
        const fc_emb_out = try arena.alloc(@max(sz_fc_emb, 64), 256);
        const fc_hid_out = try arena.alloc(@max(sz_fc_hid, 64), 256);
        const last_s_mtp = try arena.alloc(@max(sz_last_s, 64), 256);
        const target_s_stage = try arena.alloc(@max(sz_stage, 64), 256);
        const sh_up_tmp = try arena.alloc(@max(sz_sh_up, 64), 256);
        const verify_final_h = try arena.alloc(@max(sz_vfh, 64), 256);
        const verify_logits = try arena.alloc(@max(sz_vlogits, 64), 256);
        const verify_preds = try arena.alloc(@max(sz_vpreds, 64), 256);
        const verify_tp_val = try arena.alloc(@max(sz_vpreds, 64), 256);
        const verify_tp_idx = try arena.alloc(@max(sz_vpreds, 64), 256);
        const verify_argmax_val = try arena.alloc(@max(sz_vargmax, 64), 256);
        const verify_argmax_idx = try arena.alloc(@max(sz_vargmax, 64), 256);
        const snap_pool = try arena.alloc(@max(fixed_snap_stride, 64), 256);

        var kv_pager = try KvPagerMod.KvPager.init(
            allocator,
            device,
            &arena,
            cfg.kv_mode,
            &qsa_specs,
            max_slots,
            kv_blocks,
            max_seq,
            sh.h_kv_local,
            D,
        );
        errdefer kv_pager.deinit();

        const idx_k_ring = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(idx_k_ring);
        const idx_ring_save = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(idx_ring_save);
        const idx_k_comp = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(idx_k_comp);
        for (0..max_slots) |si| {
            idx_k_ring[si] = try arena.alloc(ring_sz, 256);
            idx_ring_save[si] = try arena.alloc(ring_sz, 256);
            idx_k_comp[si] = try arena.alloc(comp_sz, 256);
        }

        const desc_cnt = @max(@as(usize, 1), max_snap_descs);
        const snap_descs_buf = try device.allocMem(dev_idx, desc_cnt * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(snap_descs_buf);
        const snap_descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, desc_cnt);
        errdefer allocator.free(snap_descs_host);

        const aux_descs_buf = try device.allocMem(dev_idx, AUX_DESC_SLOTS * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(aux_descs_buf);

        return .{
            .arena = arena,
            .norm_emb = norm_emb,
            .norm_hid = norm_hid,
            .fc_emb_out = fc_emb_out,
            .fc_hid_out = fc_hid_out,
            .last_s_mtp = last_s_mtp,
            .target_s_stage = target_s_stage,
            .sh_up_tmp = sh_up_tmp,
            .verify_final_h = verify_final_h,
            .verify_logits = verify_logits,
            .verify_preds = verify_preds,
            .verify_tp_val = verify_tp_val,
            .verify_tp_idx = verify_tp_idx,
            .verify_argmax_val = verify_argmax_val,
            .verify_argmax_idx = verify_argmax_idx,
            .kv_pager = kv_pager,
            .idx_k_ring = idx_k_ring,
            .idx_ring_save = idx_ring_save,
            .idx_k_comp = idx_k_comp,
            .snap_pool = snap_pool,
            .snap_descs_buf = snap_descs_buf,
            .snap_descs_host = snap_descs_host,
            .aux_descs_buf = aux_descs_buf,
        };
    }

    pub fn deinit(self: *MtpRankRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        device.freeMem(self.aux_descs_buf);
        allocator.free(self.snap_descs_host);
        device.freeMem(self.snap_descs_buf);
        allocator.free(self.idx_k_comp);
        allocator.free(self.idx_ring_save);
        allocator.free(self.idx_k_ring);
        self.kv_pager.deinit();
        self.arena.deinit(device);
    }

    pub fn submitD2DCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        slot_idx: usize,
        src_va: u64,
        dst_va: u64,
        bytes: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (bytes == 0) return;
        std.debug.assert(slot_idx < AUX_DESC_SLOTS);
        const desc = abi.Hix2BatchCopyDesc{
            .src_va = src_va,
            .dst_va = dst_va,
            .count_u32 = @intCast(bytes / 4),
            .pad = 0,
        };
        const off = slot_idx * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.aux_descs_buf.host_ptr) |hp| {
            @memcpy(hp[off .. off + @sizeOf(abi.Hix2BatchCopyDesc)], std.mem.asBytes(&desc));
            asm volatile ("sfence" ::: .{ .memory = true });
        } else {
            try device.copyH2D(self.aux_descs_buf, off, std.mem.asBytes(&desc));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.aux_descs_buf.va + off,
            .num_descs = 1,
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    pub fn submitTargetStateCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        var n_descs: usize = 0;
        var off: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    const snap_va = self.snap_pool.va + off;
                    self.snap_descs_host[n_descs] = .{
                        .src_va = if (is_save) s.va else snap_va,
                        .dst_va = if (is_save) snap_va else s.va,
                        .count_u32 = @intCast(s.size / 4),
                        .pad = 0,
                    };
                    n_descs += 1;
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        if (n_descs == 0) return;
        const bytes = n_descs * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.snap_descs_buf.host_ptr) |hp| {
            @memcpy(hp[0..bytes], std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
            asm volatile ("sfence" ::: .{ .memory = true });
        } else {
            try device.copyH2D(self.snap_descs_buf, 0, std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.snap_descs_buf.va,
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }
};

pub const MtpRuntime = struct {
    allocator: std.mem.Allocator,
    ranks: []MtpRankRuntime,
    slots: []MtpSlotState,
    verify_scratch: spec.VerifyScratch = .{},
    draft_logits_host: []f32 = &.{},
    target_logits_host: []f32 = &.{},
    prng_state: u64 = 0x51A7_E9F1_23C4_8B07,
    prof_mtp: bool = false,

    pub fn init(allocator: std.mem.Allocator, engine: anytype) !MtpRuntime {
        const w: usize = @intCast(engine.tp_world);
        const ranks = try allocator.alloc(MtpRankRuntime, w);
        errdefer allocator.free(ranks);
        var inited: usize = 0;
        errdefer for (ranks[0..inited]) |*rr| rr.deinit(allocator, engine.device);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            ranks[r] = try MtpRankRuntime.init(
                allocator,
                engine.device,
                rk.dev_idx,
                engine.weightsMemKind(),
                engine.cfg,
                &rk.w.mc,
                rk.w.sh,
                &rk.slots[0],
            );
            inited = r + 1;
        }

        const n_slots = @max(@as(usize, 1), engine.slots.len);
        const slots = try allocator.alloc(MtpSlotState, n_slots);
        var max_draft_eff: u32 = 1;
        if (std.c.getenv("HIX2_MTP_MAX_DRAFT")) |raw_md| {
            const parsed = std.fmt.parseInt(u32, std.mem.sliceTo(raw_md, 0), 10) catch 1;
            max_draft_eff = @min(@as(u32, MAX_MTP_DRAFT), @max(@as(u32, 1), parsed));
        }
        for (slots) |*sl| {
            sl.* = .{};
            sl.sched.max_draft = max_draft_eff;
        }
        const prof_mtp = (std.c.getenv("HIX2_MTP_PROF") != null);

        return .{
            .allocator = allocator,
            .ranks = ranks,
            .slots = slots,
            .prof_mtp = prof_mtp,
        };
    }

    pub fn deinit(self: *MtpRuntime, device: hal.DeviceHAL) void {
        if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
        if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
        self.verify_scratch.deinit(self.allocator);
        self.allocator.free(self.slots);
        for (self.ranks) |*rr| rr.deinit(self.allocator, device);
        self.allocator.free(self.ranks);
    }

    pub fn resetSlot(self: *MtpRuntime, sl_idx: usize) void {
        if (sl_idx < self.slots.len) {
            self.slots[sl_idx].reset();
        }
        for (self.ranks) |*rr| {
            if (sl_idx < self.slots.len) {
                rr.kv_pager.freeSequence(sl_idx);
            }
        }
    }

    fn ensureStochasticHostBuffers(self: *MtpRuntime, vocab_size: usize) !void {
        const need_draft = MAX_MTP_DRAFT * vocab_size;
        const need_target = MAX_VERIFY_ROWS * vocab_size;
        if (self.draft_logits_host.len < need_draft) {
            if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
            self.draft_logits_host = try self.allocator.alloc(f32, need_draft);
        }
        if (self.target_logits_host.len < need_target) {
            if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
            self.target_logits_host = try self.allocator.alloc(f32, need_target);
        }
    }

    fn copyVerifyLogits(
        self: *MtpRuntime,
        engine: anytype,
        dst_full: []f32,
        m_rows: usize,
    ) !void {
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        std.debug.assert(dst_full.len >= m_rows * vocab_size);
        if (engine.tp_world == 1) {
            const v_loc: usize = engine.w.sh.vocab_local;
            const rr = &self.ranks[0];
            const sl = arena_mod.VramSlice{
                .va = rr.verify_logits.va,
                .offset = rr.verify_logits.offset,
                .size = m_rows * v_loc * 4,
            };
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(dst_full[0 .. m_rows * v_loc]), sl);
            return;
        }
        const row_buf = try self.allocator.alloc(f32, vocab_size);
        defer self.allocator.free(row_buf);
        for (0..engine.tp_world) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const v_start: usize = rk.w.sh.vocab_start;
            const v_loc: usize = rk.w.sh.vocab_local;
            const tmp = row_buf[0 .. v_loc];
            for (0..m_rows) |row| {
                const sl = arena_mod.VramSlice{
                    .va = rr.verify_logits.va + row * v_loc * 4,
                    .offset = rr.verify_logits.offset + row * v_loc * 4,
                    .size = v_loc * 4,
                };
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(tmp), sl);
                @memcpy(dst_full[row * vocab_size + v_start ..][0..v_loc], tmp);
            }
        }
    }

    /// Runs MTP forward pass over `tokens` (`m_tokens <= max_chunk`) at MTP KV positions
    /// `[pos_start .. pos_start + m_tokens)`. When `target_s_vas` is non-null, reads
    /// `[m_tokens, HCH]` target hidden states per rank; otherwise reads `last_s_mtp[sl_idx]`
    /// (for 1-token chained speculative drafting).
    pub fn mtpForwardTokens(
        self: *MtpRuntime,
        engine: anytype,
        sl_idx: usize,
        tokens: []const u32,
        target_s_vas: ?[]const u64,
        pos_start: u32,
        do_sample_last: bool,
        sampling: api.SamplingParams,
        out_logits_row: ?[]f32,
    ) !u32 {
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const m_tokens: u32 = @intCast(tokens.len);
        std.debug.assert(m_tokens > 0 and m_tokens <= engine.cfg.max_chunk);
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const D: u32 = mc.head_dim;
        const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
        const i_h: u32 = mc.indexer_n_heads;
        const i_d: u32 = mc.indexer_head_dim;
        const i_comp: u32 = mc.indexer_compress_ratio;
        const eff_budget: u32 = engine.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));
        const n_exp: u32 = mc.n_routed_experts;
        const top_k: u32 = mc.num_experts_per_tok;
        const inter_full: u32 = mc.intermediate_size;
        const vocab_size: u32 = mc.vocab_size;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));

        engine.batch_tok_offs[0] = 0;

        var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const mw = &(rk.w.mtp.?);
            const sh = rk.w.sh;
            const h_q: u32 = sh.h_q_local;
            const h_kv: u32 = sh.h_kv_local;
            sub_out_vas[r] = rk.scratch.sub_out.va;

            try rr.kv_pager.ensureRangeAllLayers(sl_idx, pos_start, m_tokens);
            try rr.kv_pager.syncTablesToDevice(engine.device, &rr.arena);
            try rk.scratch_arena.copyIn(engine.device, rk.scratch.tok_ids, std.mem.sliceAsBytes(tokens));

            const em_args = abi.Hix2Qwen4EmbedInt8Args{
                .tok_ids_va = rk.scratch.tok_ids.va,
                .row_i8_va = rk.w.embed_row_i8.va,
                .row_scale_va = rk.w.embed_row_scale.va,
                .out_f16_va = rk.scratch.x.va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .vocab_size = vocab_size,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.embed_int8, .{ m_tokens, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, q_pipe);

            const n_emb = abi.Hix2Qwen4MtpGemmaNormArgs{
                .x_va = rk.scratch.x.va,
                .weight_va = mw.pre_fc_norm_embedding.va,
                .out_va = rr.norm_emb.va,
                .m_tokens = m_tokens,
                .dim = H,
                .eps = mc.rms_norm_eps,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_gemma_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&n_emb), null, q_pipe);

            const hid_src_va: u64 = if (target_s_vas) |vas| vas[r] else rr.last_s_mtp.va + @as(u64, sl_idx) * @as(u64, HCH) * 2;
            const n_hid = abi.Hix2Qwen4MtpGemmaNormArgs{
                .x_va = hid_src_va,
                .weight_va = mw.pre_fc_norm_hidden.va,
                .out_va = rr.norm_hid.va,
                .m_tokens = m_tokens,
                .dim = HCH,
                .eps = mc.rms_norm_eps,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_gemma_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&n_hid), null, q_par);

            try forward.submitDenseEx(engine, rk, rr.norm_emb.va, mw.fc_embedding.va, rr.fc_emb_out.va, m_tokens, H, H, q_pipe);
            try forward.submitDenseEx(engine, rk, rr.norm_hid.va, mw.fc_hidden.va, rr.fc_hid_out.va, m_tokens * HC, H, H, q_par);

            const tot_elems: u32 = m_tokens * HCH;
            const ba = abi.Hix2Qwen4MtpBroadcastAddArgs{
                .hidden_proj_va = rr.fc_hid_out.va,
                .embed_proj_va = rr.fc_emb_out.va,
                .out_va = rk.scratch.s.va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .hc_count = HC,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_broadcast_add, .{ (tot_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ba), null, q_pipe);

            // MTP Layer 0 QSA
            try forward.submitHcSublayerIn(engine, rk, mw.attn_hc, m_tokens, false);
            try forward.submitDenseEx(engine, rk, rk.scratch.blk_in.va, mw.q_proj.va, rk.scratch.qsa_q_gate.va, m_tokens, h_q * 2 * D, H, q_pipe);
            try forward.submitDenseEx(engine, rk, rk.scratch.blk_in.va, mw.k_proj.va, rk.scratch.qsa_k.va, m_tokens, h_kv * D, H, q_par);
            try forward.submitDenseEx(engine, rk, rk.scratch.blk_in.va, mw.v_proj.va, rk.scratch.qsa_v.va, m_tokens, h_kv * D, H, q_par);
            try forward.submitDenseEx(engine, rk, rk.scratch.blk_in.va, mw.idx_qk.va, rk.scratch.qsa_idx_qk.va, m_tokens, (i_h + 1) * i_d, H, q_par);

            const prefill_threads: u32 = if (engine.device.gfxTarget(@intCast(rk.dev_idx)) >= 110000) 128 else 256;
            const cu_count: u32 = prefill_heuristics.cuCount(engine.device, @intCast(rk.dev_idx));
            const r_sl = &rk.slots[sl_idx];

            const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
                .qk_idx_va = rk.scratch.qsa_idx_qk.va,
                .q_ln_w_va = mw.idx_q_ln.va,
                .k_ln_w_va = mw.idx_k_ln.va,
                .q_out_va = rk.scratch.qsa_idx_q.va,
                .k_raw_ring_va = rr.idx_k_ring[sl_idx].va,
                .k_comp_va = rr.idx_k_comp[sl_idx].va,
                .m_tokens = m_tokens,
                .pos_start = pos_start,
                .idx_n_heads = i_h,
                .idx_head_dim = i_d,
                .compress_ratio = i_comp,
                .rotary_dim = rot_dim,
                .rope_theta = mc.rope_theta,
                .eps = mc.rms_norm_eps,
                .mrope_pos_va = 0,
                .mrope_len = 0,
                .rope_delta = 0,
            };
            if (m_tokens > 4 and i_h == 4 and i_d == 128) {
                try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep_prefill, .{ m_tokens, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_pipe);
            } else {
                try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep, .{ m_tokens, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_pipe);
            }
            if (!(m_tokens > 4 and ((pos_start + m_tokens) % i_comp) == 0)) {
                try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
            }

            const max_blks_per_seq: u64 = rr.kv_pager.maxLogicalBlocksForLayer(0);
            const qsa_kv_va = rr.kv_pager.kv_pool_slices[0].va;
            const qsa_bt_va = rr.kv_pager.block_table_slices[0].va + @as(u64, sl_idx) * max_blks_per_seq * 4;
            const qpa = abi.Hix2Qwen4QsaPrepArgs{
                .q_gate_va = rk.scratch.qsa_q_gate.va,
                .k_va = rk.scratch.qsa_k.va,
                .v_va = rk.scratch.qsa_v.va,
                .q_norm_w_va = mw.q_norm.va,
                .k_norm_w_va = mw.k_norm.va,
                .q_out_va = rk.scratch.qsa_q.va,
                .gate_out_va = rk.scratch.qsa_gate.va,
                .kv_pool_va = qsa_kv_va,
                .block_table_va = qsa_bt_va,
                .m_tokens = m_tokens,
                .pos_start = pos_start,
                .num_q_heads = h_q,
                .num_kv_heads = h_kv,
                .head_dim = D,
                .rotary_dim = rot_dim,
                .block_size = 16,
                .rope_theta = mc.rope_theta,
                .eps = mc.rms_norm_eps,
                .kv_mode = @backingInt(engine.cfg.kv_mode),
                .mrope_pos_va = 0,
                .mrope_len = 0,
                .rope_delta = 0,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.qsa_prep, .{ m_tokens, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, q_par);

            const seq_len_total: u32 = pos_start + m_tokens;
            const use_sparse: u32 = if (seq_len_total > eff_budget) 1 else 0;
            if (use_sparse != 0) {
                const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                    .q_idx_va = rk.scratch.qsa_idx_q.va,
                    .k_comp_va = rr.idx_k_comp[sl_idx].va,
                    .scores_scratch_va = rk.scratch.qsa_scores.va,
                    .sel_blocks_va = rk.scratch.qsa_sel_blocks.va,
                    .sel_counts_va = rk.scratch.qsa_sel_counts.va,
                    .m_tokens = m_tokens,
                    .pos_start = pos_start,
                    .seq_len_total = seq_len_total,
                    .idx_n_heads = i_h,
                    .idx_head_dim = i_d,
                    .compress_ratio = i_comp,
                    .max_sel_blocks = max_sel,
                    .idx_scale = idx_scale_qsa,
                };
                if (m_tokens > 4 and i_d == 128 and i_h <= 8) {
                    const n_vis_max: u32 = @min(seq_len_total / i_comp, (pos_start + m_tokens) / i_comp);
                    if (n_vis_max > max_sel) {
                        try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_score_gemm, .{ (n_vis_max + 63) / 64, (m_tokens + 15) / 16, 1 }, .{ prefill_threads, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_pipe);
                    }
                    try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk_select, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_pipe);
                } else {
                    try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_pipe);
                }
            }

            const span: u32 = if (use_sparse != 0) @min(seq_len_total, eff_budget) else seq_len_total;
            const sel_blks_va = if (use_sparse != 0) rk.scratch.qsa_sel_blocks.va else 0;
            const sel_cnts_va = if (use_sparse != 0) rk.scratch.qsa_sel_counts.va else 0;
            const br4_sparse_limit: u32 = if (engine.cfg.kv_mode == .fp16) eff_budget *| 8 else eff_budget *| 4;
            if (m_tokens > 8 and h_q == h_kv * 8 and D == 256 and (use_sparse == 0 or seq_len_total <= br4_sparse_limit)) {
                var sub_off: u32 = 0;
                while (sub_off < m_tokens) {
                    const sub_m: u32 = @min(m_tokens - sub_off, engine.max_split_toks);
                    const sub_splits = prefill_heuristics.computeAttnSplits(cu_count, sub_m, 4, h_kv, span, 16, 4, @intCast(types.qsa_max_splits));
                    try forward.submitQsaAttnPrefill(
                        engine,
                        rk,
                        qsa_kv_va,
                        qsa_bt_va,
                        if (use_sparse != 0) sel_blks_va + @as(u64, sub_off) * @as(u64, max_sel) * 4 else 0,
                        if (use_sparse != 0) sel_cnts_va + @as(u64, sub_off) * 4 else 0,
                        sub_off,
                        sub_m,
                        pos_start + sub_off,
                        seq_len_total,
                        use_sparse,
                        max_sel,
                        sub_splits,
                        0,
                        prefill_threads,
                        q_pipe,
                    );
                    if (sub_splits > 1) {
                        try forward.submitQsaAttnReduce(engine, rk, sub_off, sub_m, 0, sub_splits, q_pipe);
                    }
                    sub_off += sub_m;
                }
            } else {
                const can_split = (m_tokens <= engine.max_split_toks) and
                    ((m_tokens <= 4 and span >= 128) or
                    (m_tokens > 4 and prefill_heuristics.computeAttnSplits(cu_count, m_tokens, 1, h_kv, span, 16, 4, @intCast(types.qsa_max_splits)) > 1));
                _ = try forward.submitQsaAttnEx(
                    engine,
                    rk,
                    qsa_kv_va,
                    qsa_bt_va,
                    sel_blks_va,
                    sel_cnts_va,
                    0,
                    m_tokens,
                    pos_start,
                    seq_len_total,
                    use_sparse,
                    max_sel,
                    span,
                    can_split,
                    can_split,
                    0,
                    q_pipe,
                    null,
                    0,
                    1,
                );
            }

            try forward.submitDenseEx(engine, rk, rk.scratch.qsa_attn_out.va, mw.o_proj.va, rk.scratch.sub_out.va, m_tokens, H, h_q * D, q_pipe);
            _ = r_sl;
        }

        if (w > 1) {
            try engine.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tokens) * @as(usize, H), engine.tp_queues[0..w]);
        }

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const mw = &(rk.w.mtp.?);
            const sh = rk.w.sh;
            const inter_loc: u32 = sh.inter_local;
            const sh_inter_loc: u32 = sh.sh_inter_local;

            const qsa_ca = abi.Hix2Qwen4HcCombineArgs{
                .s_io_va = rk.scratch.s.va,
                .sublayer_out_va = rk.scratch.sub_out.va,
                .inj_logits_va = rk.scratch.hc_inj.va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_ca), null, q_pipe);

            // MTP Layer 0 MoE
            try forward.submitHcSublayerIn(engine, rk, mw.mlp_hc, m_tokens, false);
            if (m_tokens <= 4) {
                const ra = abi.Hix2Qwen4RouterTopk8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = mw.moe_gate.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
            } else {
                const rtr_seg = [_]abi.Hix2DenseGemmSeg{.{
                    .x_va = rk.scratch.blk_in.va,
                    .w_va = mw.moe_gate.va,
                    .out_va = rk.scratch.r_out.va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = n_exp,
                    .ldx = H,
                    .ldo = n_exp,
                    .out_f32 = 1,
                }};
                _ = try dense_gemm.submitExWithSplitK(
                    engine.device,
                    rk.q,
                    rk.dev_idx,
                    rk.k.dense_gemm,
                    m_tokens,
                    H,
                    &rtr_seg,
                    false,
                    .{ .va = rk.scratch.dense_sk_partial.va, .bytes = rk.scratch.dense_sk_partial.size },
                    null,
                    q_pipe,
                );
                const rs = abi.Hix2Qwen4RouterSelectArgs{
                    .logits_va = rk.scratch.r_out.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_tokens,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                    .pad = 0,
                    .pad2 = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.router_select_batch, .{ (m_tokens + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            }

            // Shared expert (FP16)
            try forward.submitDenseEx(engine, rk, rk.scratch.blk_in.va, mw.sh_gate.va, rk.scratch.sh_gu.va, m_tokens, sh_inter_loc, H, q_par);
            try forward.submitDenseEx(engine, rk, rk.scratch.blk_in.va, mw.sh_up.va, rr.sh_up_tmp.va, m_tokens, sh_inter_loc, H, q_par);
            const sw_args = abi.Hix2Qwen4MtpSwigluArgs{
                .gate_va = rk.scratch.sh_gu.va,
                .up_va = rr.sh_up_tmp.va,
                .out_va = rk.scratch.sh_gu.va,
                .n_elems = m_tokens * sh_inter_loc,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_swiglu, .{ (m_tokens * sh_inter_loc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, q_pipe);
            try forward.submitDenseEx(engine, rk, rk.scratch.sh_gu.va, mw.sh_down.va, rk.scratch.sh_out.va, m_tokens, H, sh_inter_loc, q_pipe);

            // Routed experts (FP16)
            const gu_args = abi.Hix2Qwen4MtpMoeGateUpArgs{
                .x_va = rk.scratch.blk_in.va,
                .w13_va = mw.experts_w13.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .hidden_size = H,
                .inter_size = inter_loc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_moe_gate_up, .{ (inter_loc + 1) / 2, m_tokens * top_k, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gu_args), null, q_par);
            const dn_args = abi.Hix2Qwen4MtpMoeDownArgs{
                .x_va = rk.scratch.gu.va,
                .w2_va = mw.experts_w2.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.r_out.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .hidden_size = H,
                .inter_size = inter_loc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_moe_down, .{ (H + 1) / 2, m_tokens * top_k, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dn_args), null, q_pipe);

            if (w == 1) {
                const mhcna = abi.Hix2Qwen4MoeHcCombineNormArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = mw.sh_gate_w.va,
                    .router_wts_va = rk.scratch.rwts.va,
                    .inj_logits_va = rk.scratch.hc_inj.va,
                    .s_io_va = rk.scratch.s.va,
                    .next_norm_w_va = mw.final_hc.norm.va,
                    .s_hat_out_va = rk.scratch.s_hat.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .top_k = top_k,
                    .hc_count = HC,
                    .inv_hc = inv_hc,
                    .eps = mc.rms_norm_eps,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.moe_hc_combine_norm, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhcna), null, q_pipe);
            } else {
                const mca = abi.Hix2Qwen4MoeCombineArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = mw.sh_gate_w.va,
                    .router_wts_va = rk.scratch.rwts.va,
                    .out_va = rk.scratch.sub_out.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .top_k = top_k,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.moe_combine, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca), null, q_pipe);
            }
        }

        if (w > 1) {
            try engine.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tokens) * @as(usize, H), engine.tp_queues[0..w]);
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const mw = &(rk.w.mtp.?);
                const mlp_ca = abi.Hix2Qwen4HcCombineArgs{
                    .s_io_va = rk.scratch.s.va,
                    .sublayer_out_va = rk.scratch.sub_out.va,
                    .inj_logits_va = rk.scratch.hc_inj.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .hc_count = HC,
                    .inv_hc = inv_hc,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mlp_ca), null, q_pipe);
                const f_na = abi.Hix2Qwen4HcNormArgs{
                    .x_va = rk.scratch.s.va,
                    .weight_va = mw.final_hc.norm.va,
                    .out_va = rk.scratch.s_hat.va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .hc_count = HC,
                    .eps = mc.rms_norm_eps,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, q_pipe);
            }
        }

        _ = inter_full;

        // Save last token's multi_hidden for chained speculative steps & optionally sample draft token.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const mw = &(rk.w.mtp.?);
            const last_off: u64 = @as(u64, m_tokens - 1) * @as(u64, HCH) * 2;
            try rr.submitD2DCopy(
                engine.device,
                rk.q,
                rk.k.batch_copy_u32,
                0,
                rk.scratch.s.va + last_off,
                rr.last_s_mtp.va + @as(u64, sl_idx) * @as(u64, HCH) * 2,
                HCH * 2,
                q_pipe,
            );
            if (do_sample_last) {
                if (m_tokens > 1) {
                    try rr.submitD2DCopy(
                        engine.device,
                        rk.q,
                        rk.k.batch_copy_u32,
                        1,
                        rk.scratch.s_hat.va + last_off,
                        rk.scratch.s_hat.va,
                        HCH * 2,
                        q_pipe,
                    );
                }
                try forward.submitHcDownUp(engine, rk, mw.final_hc.down.va, 0, mw.final_hc.up.va, rk.scratch.final_h.va, 1);
                try forward.submitV5Dense(engine, rk, rk.scratch.final_h.va, rk.w.lm_head, rk.scratch.logits.va, 1, rk.w.sh.vocab_local, true);
            }
            if (!do_sample_last) {
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
        }

        if (!do_sample_last) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            return 0;
        }

        // Greedy GPU argmax vs stochastic host logits readback
        if (!(sampling.temperature > 0.0)) {
            if (w == 1) {
                const rk = engine.rankAt(0);
                const use_two_stage = (vocab_size >= 4096);
                const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
                const out_tok_va = engine.stepOutTokVa(0, rk);
                if (use_two_stage) {
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = rk.scratch.logits.va,
                        .part_val_va = rk.scratch.argmax_part_val.va,
                        .part_idx_va = rk.scratch.argmax_part_idx.va,
                        .vocab_size = vocab_size,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, q_pipe);
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rk.scratch.argmax_part_val.va,
                        .part_idx_va = rk.scratch.argmax_part_idx.va,
                        .out_tok_va = out_tok_va,
                        .out_val_va = 0,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, q_pipe);
                } else {
                    const am_args = abi.Hix2SoftcapArgmaxArgs{
                        .logits_va = rk.scratch.logits.va,
                        .out_tok_va = out_tok_va,
                        .vocab_size = vocab_size,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, q_pipe);
                }
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                var tok_out: u32 = 0;
                if (engine.step_io_bufs[0]) |io_buf| {
                    if (io_buf.host_ptr) |hp| {
                        asm volatile ("lfence" ::: .{ .memory = true });
                        tok_out = std.mem.readInt(u32, hp[engine.step_io_out_off..][0..4], .little);
                        return tok_out;
                    }
                }
                try rk.scratch_arena.copyOut(engine.device, std.mem.asBytes(&tok_out), .{ .va = rk.scratch.out_tok.va, .offset = rk.scratch.out_tok.offset, .size = 4 });
                return tok_out;
            } else {
                var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
                var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const v_loc: u32 = rk.w.sh.vocab_local;
                    val_vas[r] = rk.scratch.argmax_tp_val.va;
                    idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                    out_tok_vas[r] = engine.stepOutTokVa(r, rk);
                    vocab_offs[r] = rk.w.sh.vocab_start;
                    tp_sigs_val[r] = rk.sig.*;
                    if (v_loc >= 4096) {
                        const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                        const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                            .logits_va = rk.scratch.logits.va,
                            .part_val_va = rk.scratch.argmax_part_val.va,
                            .part_idx_va = rk.scratch.argmax_part_idx.va,
                            .vocab_size = v_loc,
                            .softcap = mc.final_logit_softcapping,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, q_pipe);
                        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                            .part_val_va = rk.scratch.argmax_part_val.va,
                            .part_idx_va = rk.scratch.argmax_part_idx.va,
                            .out_tok_va = rk.scratch.argmax_tp_idx.va,
                            .out_val_va = rk.scratch.argmax_tp_val.va,
                            .num_parts = n_parts_tp,
                            .pad = 0,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, q_pipe);
                    } else {
                        const sav = abi.Hix2SoftcapArgmaxValArgs{
                            .logits_va = rk.scratch.logits.va,
                            .out_val_va = rk.scratch.argmax_tp_val.va,
                            .out_idx_va = rk.scratch.argmax_tp_idx.va,
                            .vocab_size = v_loc,
                            .softcap = mc.final_logit_softcapping,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, q_pipe);
                    }
                }
                try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], tp_sigs_val[0..w]);
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
                var tok_out: u32 = 0;
                const rk0 = engine.rankAt(0);
                if (engine.step_io_bufs[0]) |io_buf| {
                    if (io_buf.host_ptr) |hp| {
                        asm volatile ("lfence" ::: .{ .memory = true });
                        tok_out = std.mem.readInt(u32, hp[engine.step_io_out_off..][0..4], .little);
                        return tok_out;
                    }
                }
                try rk0.scratch_arena.copyOut(engine.device, std.mem.asBytes(&tok_out), .{ .va = rk0.scratch.out_tok.va, .offset = rk0.scratch.out_tok.offset, .size = 4 });
                return tok_out;
            }
        }

        // Stochastic draft sampling: read full draft logits so verifyStochasticF32WithScratch is 100% exact.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        const lg_row = out_logits_row orelse return error.InvalidArgument;
        try engine.copyOutFullLogits(lg_row, 0);
        const rand_u = util.sampling.nextPrngU01(&self.prng_state, 0);
        const sp_u = util.sampling.SamplingParams{
            .temperature = sampling.temperature,
            .top_p = sampling.top_p,
            .top_k = sampling.top_k,
            .seed = sampling.seed,
        };
        return util.sampling.sampleFromLogits(lg_row[0..vocab_size], sp_u, mc.final_logit_softcapping, rand_u);
    }

    /// Evaluates target `final_hc` + `lm_head` on `m_rows` pre-mixer hidden rows currently
    /// sitting in `rk.scratch.s[0 .. m_rows * HCH]` on each rank.
    fn evalTargetVerifyHead(
        self: *MtpRuntime,
        engine: anytype,
        m_rows: u32,
        need_full_logits: bool,
        out_preds: []u32,
        out_logits_f32: ?[]f32,
    ) !void {
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const vocab_size: u32 = mc.vocab_size;

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const v_loc: u32 = rk.w.sh.vocab_local;
            const f_na = abi.Hix2Qwen4HcNormArgs{
                .x_va = rk.scratch.s.va,
                .weight_va = rk.w.final_hc_norm.va,
                .out_va = rk.scratch.s_hat.va,
                .m_tokens = m_rows,
                .hidden_size = H,
                .hc_count = HC,
                .eps = mc.rms_norm_eps,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m_rows, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, q_pipe);
            try forward.submitHcDownUp(engine, rk, rk.w.final_hc_down.va, 0, rk.w.final_hc_up.va, rr.verify_final_h.va, m_rows);
            try forward.submitV5Dense(engine, rk, rr.verify_final_h.va, rk.w.lm_head, rr.verify_logits.va, m_rows, v_loc, true);
        }

        if (need_full_logits) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            try self.copyVerifyLogits(engine, out_logits_f32.?, m_rows);
            return;
        }

        if (w == 1) {
            const rk = engine.rankAt(0);
            const rr = &self.ranks[0];
            const use_two_stage = (vocab_size >= 4096);
            const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
            for (0..m_rows) |row| {
                const lg_va = rr.verify_logits.va + @as(u64, row) * @as(u64, vocab_size) * 4;
                const pred_va = rr.verify_preds.va + @as(u64, row) * 4;
                const opts = if (row == 0) q_pipe else q_par;
                if (use_two_stage) {
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = lg_va,
                        .part_val_va = rr.verify_argmax_val.va + @as(u64, row) * 64 * 4,
                        .part_idx_va = rr.verify_argmax_idx.va + @as(u64, row) * 64 * 4,
                        .vocab_size = vocab_size,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, opts);
                } else {
                    const am_args = abi.Hix2SoftcapArgmaxArgs{
                        .logits_va = lg_va,
                        .out_tok_va = pred_va,
                        .vocab_size = vocab_size,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, opts);
                }
            }
            if (use_two_stage) {
                for (0..m_rows) |row| {
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rr.verify_argmax_val.va + @as(u64, row) * 64 * 4,
                        .part_idx_va = rr.verify_argmax_idx.va + @as(u64, row) * 64 * 4,
                        .out_tok_va = rr.verify_preds.va + @as(u64, row) * 4,
                        .out_val_va = 0,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (row == 0) q_pipe else q_par);
                }
            }
            try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(out_preds[0..m_rows]), .{
                .va = rr.verify_preds.va,
                .offset = rr.verify_preds.offset,
                .size = m_rows * 4,
            });
        } else {
            var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
            var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const v_loc: u32 = rk.w.sh.vocab_local;
                val_vas[r] = rr.verify_tp_val.va;
                idx_vas[r] = rr.verify_tp_idx.va;
                out_tok_vas[r] = rr.verify_preds.va;
                vocab_offs[r] = rk.w.sh.vocab_start;
                tp_sigs_val[r] = rk.sig.*;
                if (v_loc >= 4096) {
                    const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                    for (0..m_rows) |row| {
                        const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                            .logits_va = rr.verify_logits.va + @as(u64, row) * @as(u64, v_loc) * 4,
                            .part_val_va = rr.verify_argmax_val.va + @as(u64, row) * 64 * 4,
                            .part_idx_va = rr.verify_argmax_idx.va + @as(u64, row) * 64 * 4,
                            .vocab_size = v_loc,
                            .softcap = mc.final_logit_softcapping,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, if (row == 0) q_pipe else q_par);
                    }
                    for (0..m_rows) |row| {
                        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                            .part_val_va = rr.verify_argmax_val.va + @as(u64, row) * 64 * 4,
                            .part_idx_va = rr.verify_argmax_idx.va + @as(u64, row) * 64 * 4,
                            .out_tok_va = rr.verify_tp_idx.va + @as(u64, row) * 4,
                            .out_val_va = rr.verify_tp_val.va + @as(u64, row) * 4,
                            .num_parts = n_parts_tp,
                            .pad = 0,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (row == 0) q_pipe else q_par);
                    }
                } else {
                    for (0..m_rows) |row| {
                        const sav = abi.Hix2SoftcapArgmaxValArgs{
                            .logits_va = rr.verify_logits.va + @as(u64, row) * @as(u64, v_loc) * 4,
                            .out_val_va = rr.verify_tp_val.va + @as(u64, row) * 4,
                            .out_idx_va = rr.verify_tp_idx.va + @as(u64, row) * 4,
                            .vocab_size = v_loc,
                            .softcap = mc.final_logit_softcapping,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (row == 0) q_pipe else q_par);
                    }
                }
            }
            try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], m_rows, engine.tp_queues[0..w], tp_sigs_val[0..w]);
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            const rr0 = &self.ranks[0];
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(out_preds[0..m_rows]), .{
                .va = rr0.verify_preds.va,
                .offset = rr0.verify_preds.offset,
                .size = m_rows * 4,
            });
        }
    }

    fn stageTargetSFromScratch(
        self: *MtpRuntime,
        engine: anytype,
        src_tok_off: usize,
        n_toks: usize,
    ) ![abi.HIX2_TP_MAX_WORLD]u64 {
        const w: usize = @intCast(engine.tp_world);
        const HCH: usize = @as(usize, engine.w.mc.hc_count) * @as(usize, engine.w.mc.hidden_size);
        var vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.submitD2DCopy(
                engine.device,
                rk.q,
                rk.k.batch_copy_u32,
                2,
                rk.scratch.s.va + src_tok_off * HCH * 2,
                rr.target_s_stage.va,
                n_toks * HCH * 2,
                q_pipe,
            );
            vas[r] = rr.target_s_stage.va;
        }
        return vas;
    }

    /// Syncs a completed target prefill chunk (`next_tokens.len == len`) into MTP KV cache.
    /// Expects `rk.scratch.s + src_tok_off * HCH * 2` to hold the target pre-mixer hidden states.
    pub fn syncPrefillChunk(
        self: *MtpRuntime,
        engine: anytype,
        sl: *const types.Qwen4SeqSlot,
        src_tok_off: usize,
        pos_start: u32,
        next_tokens: []const u32,
        is_last: bool,
    ) !void {
        const ms = &self.slots[sl.slot_idx];
        if (ms.last_req_id != sl.req_id) {
            ms.last_req_id = sl.req_id;
            ms.sched.resetForRequest();
            ms.reset();
            for (self.ranks) |*rr| rr.kv_pager.freeSequence(sl.slot_idx);
        }
        if (pos_start != ms.synced_pos) {
            // Radix prefix hit bypassed earlier target prefill; cannot anchor MTP without prior hidden states.
            return;
        }
        if (next_tokens.len == 0) return;

        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_last and is_stoch) {
            try self.ensureStochasticHostBuffers(vocab_size);
        }

        const vas = try self.stageTargetSFromScratch(engine, src_tok_off, next_tokens.len);
        const out_lg: ?[]f32 = if (is_last and is_stoch) self.draft_logits_host[0..vocab_size] else null;
        const d0 = try self.mtpForwardTokens(
            engine,
            sl.slot_idx,
            next_tokens,
            vas[0..w],
            pos_start,
            is_last,
            sl.sampling,
            out_lg,
        );
        ms.synced_pos += next_tokens.len;
        if (is_last) {
            ms.first_draft_tok = d0;
            ms.next_draft_valid = true;
        }
    }

    /// Runs one Qwen4 MTP speculative decode step for solo decoding slot `sl`.
    /// Returns `true` if handled (either via MTP verify+rollback or sync-preserving fallback).
    pub fn runDecodeSpecStep(
        self: *MtpRuntime,
        engine: anytype,
        sl: *types.Qwen4SeqSlot,
    ) !bool {
        const ms = &self.slots[sl.slot_idx];
        if (ms.synced_pos != sl.processed_pos or !ms.next_draft_valid) return false;

        const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
        const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
        const max_room: usize = @min(rem_toks, rem_seq);
        if (max_room <= 1 or sl.processed_pos + MAX_VERIFY_ROWS + 2 >= engine.cfg.max_seq_len) return false;

        const k_sched = ms.sched.stepSelectK(1);
        const k_draft: usize = @min(@as(usize, k_sched), @min(max_room - 1, MAX_MTP_DRAFT));
        if (k_draft == 0) {
            // Cooldown pause: run 1 standard forwardBatch decode step and keep MTP synced
            // so periodic cooldown re-probes can cleanly resume drafting.
            const pos_before = sl.processed_pos;
            const prev_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
            var out_tok: [1]u32 = .{0};
            engine.mtp_capture_sync = true;
            defer engine.mtp_capture_sync = false;
            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = prev_tok,
                .pos_start = @intCast(pos_before),
                .do_sample = true,
                .sampling = sl.sampling,
            };
            try engine.forwardBatch(engine.batch_items[0..1], &out_tok);
            sl.processed_pos += 1;
            engine.total_decode_steps += 1;
            if (engine.cfg.decode_snapshot_interval > 0 and sl.processed_pos % engine.cfg.decode_snapshot_interval == 0) {
                try engine.captureRadixPrefix(sl);
            }
            const next_tok = out_tok[0];
            try engine.recordGeneratedToken(sl, next_tok);
            if (sl.in_use and sl.req_id == ms.last_req_id) {
                const is_stoch = (sl.sampling.temperature > 0.0);
                const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
                if (is_stoch) try self.ensureStochasticHostBuffers(vocab_size);
                const vas = try self.stageTargetSFromScratch(engine, 0, 1);
                const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                const d0 = try self.mtpForwardTokens(
                    engine,
                    sl.slot_idx,
                    &[_]u32{next_tok},
                    vas[0..@intCast(engine.tp_world)],
                    @intCast(pos_before),
                    true,
                    sl.sampling,
                    out_lg,
                );
                ms.synced_pos = pos_before + 1;
                ms.first_draft_tok = d0;
                ms.next_draft_valid = true;
            }
            return true;
        }

        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_stoch) try self.ensureStochasticHostBuffers(vocab_size);
        const prof_mtp = self.prof_mtp;
        const t_step0 = if (prof_mtp) util.common.nowNs() else 0;

        const pos_before = sl.processed_pos;

        // 1. Save MTP indexer tail ring (`1 KiB`) before chained speculative drafting (> 1 token)
        //    so truncation back to `pos_before` restores exact indexer state on every mod-4 boundary.
        if (k_draft > 1) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const rsz = rr.idx_k_ring[sl.slot_idx].size;
                try rr.submitD2DCopy(
                    engine.device,
                    rk.q,
                    rk.k.batch_copy_u32,
                    3,
                    rr.idx_k_ring[sl.slot_idx].va,
                    rr.idx_ring_save[sl.slot_idx].va,
                    rsz,
                    q_pipe,
                );
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
        }

        // 2. Collect `k_draft` speculative tokens (`d_0` already ready; chain `d_1 .. d_{k-1}`).
        var draft_toks: [MAX_MTP_DRAFT]u32 = @splat(0);
        draft_toks[0] = ms.first_draft_tok;
        for (1..k_draft) |di| {
            const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[di * vocab_size ..][0..vocab_size] else null;
            draft_toks[di] = try self.mtpForwardTokens(
                engine,
                sl.slot_idx,
                &[_]u32{draft_toks[di - 1]},
                null,
                @intCast(pos_before + di - 1),
                true,
                sl.sampling,
                out_lg,
            );
        }

        const t_after_draft = if (prof_mtp) util.common.nowNs() else 0;

        // 3. Ensure target KV capacity for `ver_n = k_draft + 1` tokens at `pos_before`.
        const ver_n: usize = k_draft + 1;
        if (engine.kv_pager) |_| {
            const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const end_blks = (pos_before + ver_n + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const need = end_blks -| cur_blks;
            if (need > 0) {
                const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                if (!ok) return false;
            }
            try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, ver_n);
        }

        // 4. Snapshot target non-KV slot state (PLE conv, GDN conv/rec, QSA idx ring) in VRAM.
        // Queue barrier (`q_pipe`) orders this snapshot strictly before Step 5 on `rk.q`.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.submitTargetStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], true, q_pipe);
            if (prof_mtp) try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        if (prof_mtp) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
        }

        const t_after_save = if (prof_mtp) util.common.nowNs() else 0;

        // 5. Target batched forward over `ver_in = [last_tok, d_0 .. d_{k_draft-1}]`.
        // Temporarily append draft tokens to `sl.history` so PLE n-gram hashing
        // in `forwardBatch` / `PleWorker` can index `pos_before .. pos_before + ver_n`.
        var ver_in: [MAX_VERIFY_ROWS]u32 = undefined;
        ver_in[0] = sl.history.items[sl.history.items.len - 1];
        @memcpy(ver_in[1..ver_n], draft_toks[0..k_draft]);

        const orig_hist_len = sl.history.items.len;
        try sl.history.appendSlice(engine.allocator, draft_toks[0..k_draft]);
        errdefer sl.history.items.len = orig_hist_len;

        var dummy_out: [1]u32 = .{0};
        engine.mtp_capture_sync = true;
        defer engine.mtp_capture_sync = false;
        engine.batch_items[0] = .{
            .sl = sl,
            .tokens = ver_in[0..ver_n],
            .pos_start = @intCast(pos_before),
            .do_sample = false,
            .sampling = sl.sampling,
        };
        try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
        const t_after_vfwd = if (prof_mtp) util.common.nowNs() else 0;

        // 6. Evaluate target LM head on all `ver_n` rows and verify losslessly.
        var ver_preds: [MAX_VERIFY_ROWS]u32 = @splat(0);
        var n_accepted: usize = 0;
        var bonus_or_fix_tok: u32 = 0;
        if (!is_stoch) {
            try self.evalTargetVerifyHead(engine, @intCast(ver_n), false, &ver_preds, null);
            var acc: usize = 0;
            while (acc < k_draft) : (acc += 1) {
                if (ver_preds[acc] != draft_toks[acc]) break;
            }
            n_accepted = acc;
            bonus_or_fix_tok = ver_preds[n_accepted];
        } else {
            const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
            try self.evalTargetVerifyHead(engine, @intCast(ver_n), true, &ver_preds, t_logits);
            const vres = try spec.verifyStochasticF32WithScratch(
                self.allocator,
                &self.verify_scratch,
                draft_toks[0..k_draft],
                self.draft_logits_host[0 .. k_draft * vocab_size],
                t_logits,
                vocab_size,
                engine.w.mc.final_logit_softcapping,
                @floatCast(sl.sampling.temperature),
                sl.sampling.top_k,
                @floatCast(sl.sampling.top_p),
                &self.prng_state,
            );
            n_accepted = vres.n_accepted;
            bonus_or_fix_tok = vres.bonus_or_fix_tok;
        }

        const commit_n: usize = n_accepted + 1;
        const t_after_vhead = if (prof_mtp) util.common.nowNs() else 0;
        engine.total_spec_steps += 1;
        engine.total_spec_proposed += k_draft;
        engine.total_spec_accepted += n_accepted;
        ms.sched.observe(@intCast(n_accepted), @intCast(k_draft));

        // 7. Commit or rollback target state + capture committed target hidden states `S[pos_before .. pos_before+commit_n)`.
        var target_s_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        if (commit_n == ver_n) {
            target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
            sl.processed_pos = pos_before + commit_n;
        } else {
            sl.history.items.len = orig_hist_len + n_accepted;
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.submitTargetStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], false, q_pipe);
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            engine.truncateSequenceAllRanks(sl.slot_idx, pos_before);

            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = ver_in[0..commit_n],
                .pos_start = @intCast(pos_before),
                .do_sample = false,
                .sampling = sl.sampling,
            };
            try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
            target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
            sl.processed_pos = pos_before + commit_n;
        }
        sl.history.items.len = orig_hist_len;
        const t_after_rerun = if (prof_mtp) util.common.nowNs() else 0;

        engine.total_decode_steps += commit_n;

        // 8. Emit all committed tokens (`draft_toks[0..n_accepted]` + `bonus_or_fix_tok`).
        var emit_toks: [MAX_VERIFY_ROWS]u32 = undefined;
        @memcpy(emit_toks[0..n_accepted], draft_toks[0..n_accepted]);
        emit_toks[n_accepted] = bonus_or_fix_tok;

        const saved_req_id = ms.last_req_id;
        for (emit_toks[0..commit_n]) |tok| {
            try engine.recordGeneratedToken(sl, tok);
            if (!sl.in_use or sl.req_id != saved_req_id) break;
        }

        // 9. Truncate temporary draft MTP KV back to `pos_before` and sync committed tokens.
        if (k_draft > 1) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const rsz = rr.idx_k_ring[sl.slot_idx].size;
                try rr.submitD2DCopy(
                    engine.device,
                    rk.q,
                    rk.k.batch_copy_u32,
                    4,
                    rr.idx_ring_save[sl.slot_idx].va,
                    rr.idx_k_ring[sl.slot_idx].va,
                    rsz,
                    q_pipe,
                );
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
        }
        for (self.ranks) |*rr| rr.kv_pager.truncateSequence(sl.slot_idx, pos_before);

        if (sl.in_use and sl.req_id == saved_req_id) {
            const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
            const d0 = try self.mtpForwardTokens(
                engine,
                sl.slot_idx,
                emit_toks[0..commit_n],
                target_s_vas[0..w],
                @intCast(pos_before),
                true,
                sl.sampling,
                out_lg,
            );
            ms.synced_pos = pos_before + commit_n;
            ms.first_draft_tok = d0;
            ms.next_draft_valid = true;
            if (prof_mtp) {
                const t_end = util.common.nowNs();
                std.debug.print(
                    "[MTP_PROF] k={d} acc={d} draft={d:.2}ms save={d:.2}ms vfwd={d:.2}ms vhead={d:.2}ms rerun={d:.2}ms post={d:.2}ms tot={d:.2}ms\n",
                    .{
                        k_draft,
                        n_accepted,
                        @as(f64, @floatFromInt(t_after_draft -| t_step0)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_save -| t_after_draft)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_vfwd -| t_after_save)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_vhead -| t_after_vfwd)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_rerun -| t_after_vhead)) / 1.0e6,
                        @as(f64, @floatFromInt(t_end -| t_after_rerun)) / 1.0e6,
                        @as(f64, @floatFromInt(t_end -| t_step0)) / 1.0e6,
                    },
                );
            }
            if (engine.cfg.decode_snapshot_interval > 0 and
                (sl.processed_pos / engine.cfg.decode_snapshot_interval) > (pos_before / engine.cfg.decode_snapshot_interval))
            {
                try engine.captureRadixPrefix(sl);
            }
        } else {
            ms.reset();
        }
        return true;
    }
};
