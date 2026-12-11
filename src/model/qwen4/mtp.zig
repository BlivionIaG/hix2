const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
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
const megakernel = @import("megakernel.zig");
const ngram = @import("ngram.zig");
const prof_mod = @import("../../sched/prof.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;

pub const MAX_MTP_DRAFT: usize = 4;
pub const MAX_VERIFY_ROWS: usize = MAX_MTP_DRAFT + 1;
pub const COOLDOWN_S_CAP: usize = 32;
const AUX_DESC_SLOTS: usize = 8;
const SNAP_COPY_CHUNK_BYTES: usize = 256 * 1024;
const MTP_GRAPH_CAP: usize = 16;
const MTP_GRAPH_KA_CAP: usize = 256 * 1024;

pub const MtpGraphKey = struct {
    slot_idx: u8,
    m_tokens: u8,
    src_mode: u8,
    do_sample_last: u8,
    use_sparse: u8,
    split_cnt: u8,
};

pub const MtpGraphCache = aql_graph.AqlGraphCache(MtpGraphKey, MTP_GRAPH_CAP, MTP_GRAPH_KA_CAP);

pub const MtpSlotState = struct {
    synced_pos: usize = 0,
    next_draft_valid: bool = false,
    first_draft_tok: u32 = 0,
    cooldown_pending: u32 = 0,
    last_req_id: u64 = 0,
    sched: spec.AdaptiveSpecSchedule = .{
        .max_draft = 3,
        .ema_accept = 0.65,
        .initial_ema = 0.65,
        .decay = 0.85,
        .min_ema = 0.42,
        .cooldown_interval = 24,
        .probe_k = 1,
        .k7_ema = 2.0,
        .k5_ema = 2.0,
        .k4_ema = 2.0,
        .k3_ema = 0.88,
        .k2_ema = 0.74,
    },

    pub fn reset(self: *MtpSlotState) void {
        self.synced_pos = 0;
        self.next_draft_valid = false;
        self.first_draft_tok = 0;
        self.cooldown_pending = 0;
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
    q4_part_val: arena_mod.VramSlice,
    q4_part_idx: arena_mod.VramSlice,
    cooldown_s: []arena_mod.VramSlice,
    dev_idx: u32 = 0,
    cd_q: ?hal.QueueHandle = null,
    cd_sig: ?hal.Signal = null,
    kv_pager: KvPagerMod.KvPager,
    idx_k_ring: []arena_mod.VramSlice,
    idx_ring_save: []arena_mod.VramSlice,
    idx_k_comp: []arena_mod.VramSlice,
    snap_pool: arena_mod.VramSlice,
    snap_pool_b2: arena_mod.VramSlice,
    snap_pool_b3: arena_mod.VramSlice,
    snap_descs_buf: hal.GpuBuf,
    snap_descs_host: []abi.Hix2BatchCopyDesc,
    aux_descs_buf: hal.GpuBuf,
    verify_preds_host: hal.GpuBuf,
    tok_ids_host: hal.GpuBuf,
    out_tok_host: hal.GpuBuf,
    graph_cache: MtpGraphCache = .{},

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
        const kv_blocks: usize = if (cfg.kv_blocks_per_layer > 0)
            @min(max_slots * num_blks_per_seq, cfg.kv_blocks_per_layer + 2 * max_slots)
        else
            max_slots * num_blks_per_seq;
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
                if (s.size > 0) {
                    max_snap_descs += (s.size + SNAP_COPY_CHUNK_BYTES - 1) / SNAP_COPY_CHUNK_BYTES;
                }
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
        const sz_q4_part = 256 * 4;
        const cooldown_s_sz = COOLDOWN_S_CAP * HCH * 2;

        var arena_bytes: usize = 64 * 1024 + kv_arena_bytes +
            3 * (std.mem.alignForward(usize, fixed_snap_stride, 256) + 256);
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
            sz_q4_part,
            sz_q4_part,
        };
        for (slices_sz) |sz| arena_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
        arena_bytes += max_slots * (std.mem.alignForward(usize, ring_sz, 256) * 2 +
            std.mem.alignForward(usize, comp_sz, 256) +
            std.mem.alignForward(usize, cooldown_s_sz, 256) + 1280);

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
        const q4_part_val = try arena.alloc(sz_q4_part, 256);
        const q4_part_idx = try arena.alloc(sz_q4_part, 256);
        const snap_pool = try arena.alloc(@max(fixed_snap_stride, 64), 256);
        const snap_pool_b2 = try arena.alloc(@max(fixed_snap_stride, 64), 256);
        const snap_pool_b3 = try arena.alloc(@max(fixed_snap_stride, 64), 256);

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
        const cooldown_s = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(cooldown_s);
        for (0..max_slots) |si| {
            idx_k_ring[si] = try arena.alloc(ring_sz, 256);
            idx_ring_save[si] = try arena.alloc(ring_sz, 256);
            idx_k_comp[si] = try arena.alloc(comp_sz, 256);
            cooldown_s[si] = try arena.alloc(cooldown_s_sz, 256);
        }

        const desc_cnt = @max(@as(usize, 1), max_snap_descs);
        const snap_descs_buf = try device.allocMem(dev_idx, desc_cnt * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(snap_descs_buf);
        const snap_descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, desc_cnt);
        errdefer allocator.free(snap_descs_host);

        const aux_descs_buf = try device.allocMem(dev_idx, AUX_DESC_SLOTS * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(aux_descs_buf);

        const verify_preds_host = try device.allocMem(dev_idx, 64, .host_pinned);
        errdefer device.freeMem(verify_preds_host);

        const tok_ids_host = try device.allocMem(dev_idx, std.mem.alignForward(usize, max_chunk * 4, 64), .host_pinned);
        errdefer device.freeMem(tok_ids_host);

        const out_tok_host = try device.allocMem(dev_idx, 64, .host_pinned);
        errdefer device.freeMem(out_tok_host);

        var cd_q: ?hal.QueueHandle = null;
        var cd_sig: ?hal.Signal = null;
        if (cfg.enable_megakernel) {
            cd_q = try device.createQueue(dev_idx, .normal);
            errdefer if (cd_q) |cq| device.destroyQueue(cq);
            cd_sig = try device.allocSignal(dev_idx);
        }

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
            .q4_part_val = q4_part_val,
            .q4_part_idx = q4_part_idx,
            .cooldown_s = cooldown_s,
            .dev_idx = dev_idx,
            .cd_q = cd_q,
            .cd_sig = cd_sig,
            .kv_pager = kv_pager,
            .idx_k_ring = idx_k_ring,
            .idx_ring_save = idx_ring_save,
            .idx_k_comp = idx_k_comp,
            .snap_pool = snap_pool,
            .snap_pool_b2 = snap_pool_b2,
            .snap_pool_b3 = snap_pool_b3,
            .snap_descs_buf = snap_descs_buf,
            .snap_descs_host = snap_descs_host,
            .aux_descs_buf = aux_descs_buf,
            .verify_preds_host = verify_preds_host,
            .tok_ids_host = tok_ids_host,
            .out_tok_host = out_tok_host,
        };
    }

    pub fn deinit(self: *MtpRankRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        self.graph_cache.deinit();
        if (self.cd_sig) |cs| device.freeSignal(self.dev_idx, cs);
        if (self.cd_q) |cq| device.destroyQueue(cq);
        device.freeMem(self.out_tok_host);
        device.freeMem(self.tok_ids_host);
        device.freeMem(self.verify_preds_host);
        device.freeMem(self.aux_descs_buf);
        allocator.free(self.snap_descs_host);
        device.freeMem(self.snap_descs_buf);
        allocator.free(self.cooldown_s);
        allocator.free(self.idx_k_comp);
        allocator.free(self.idx_ring_save);
        allocator.free(self.idx_k_ring);
        self.kv_pager.deinit();
        self.arena.deinit(device);
    }

    pub fn prepareD2DCopyDesc(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        slot_idx: usize,
        src_va: u64,
        dst_va: u64,
        bytes: usize,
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
    }

    pub fn launchD2DCopySlot(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        slot_idx: usize,
        bytes: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (bytes == 0) return;
        std.debug.assert(slot_idx < AUX_DESC_SLOTS);
        const off = slot_idx * @sizeOf(abi.Hix2BatchCopyDesc);
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.aux_descs_buf.va + off,
            .num_descs = 1,
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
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
        try self.prepareD2DCopyDesc(device, slot_idx, src_va, dst_va, bytes);
        try self.launchD2DCopySlot(device, q, batch_copy_u32, slot_idx, bytes, opts);
    }

    pub fn submitBankStateCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        bank: u8,
        to_bank: bool,
        opts: hal.DispatchOpts,
    ) !void {
        std.debug.assert(bank >= 1 and bank <= 3);
        const pool_va = switch (bank) {
            1 => self.snap_pool.va,
            2 => self.snap_pool_b2.va,
            else => self.snap_pool_b3.va,
        };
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
                    const snap_va = pool_va + off;
                    var chunk_off: usize = 0;
                    while (chunk_off < s.size) {
                        const chunk_bytes = @min(SNAP_COPY_CHUNK_BYTES, s.size - chunk_off);
                        self.snap_descs_host[n_descs] = .{
                            .src_va = (if (to_bank) s.va else snap_va) + chunk_off,
                            .dst_va = (if (to_bank) snap_va else s.va) + chunk_off,
                            .count_u32 = @intCast(chunk_bytes / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        chunk_off += chunk_bytes;
                    }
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

    pub fn submitTargetStateCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitBankStateCopy(device, q, batch_copy_u32, sl, 1, is_save, opts);
    }

    pub fn populateVerifyBankLayerStates(
        self: *const MtpRankRuntime,
        slots: []const types.Qwen4SeqSlot,
        layers: []const types.LayerWeights,
        bank: u8,
        kv_pager_opt: *const ?KvPagerMod.KvPager,
        out: []megakernel.SlotLayerStateInput,
    ) void {
        const num_layers = layers.len;
        std.debug.assert(out.len == slots.len * num_layers);
        std.debug.assert(bank < abi.HIX2_QWEN4_VERIFY_BANKS);
        if (bank == 0) {
            for (slots, 0..) |*sl, si| {
                for (layers, 0..) |*lw, l| {
                    const is_qsa = (lw.attn == .qsa);
                    const bt_va: u64 = if (is_qsa) blk: {
                        if (kv_pager_opt.*) |*kp| {
                            const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                            break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                        }
                        break :blk 0;
                    } else 0;
                    out[si * num_layers + l] = .{
                        .ple_conv_state_va = if (lw.ple != null) sl.ple_conv_state[lw.ple_idx].va else 0,
                        .gdn_conv_state_va = if (!is_qsa) sl.gdn_conv_state[lw.sub_idx].va else 0,
                        .gdn_rec_state_va = if (!is_qsa) sl.gdn_rec_state[lw.sub_idx].va else 0,
                        .qsa_block_table_va = bt_va,
                        .qsa_idx_k_ring_va = if (is_qsa) sl.qsa_idx_k_ring[lw.sub_idx].va else 0,
                        .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                    };
                }
            }
            return;
        }

        const pool_va = switch (bank) {
            1 => self.snap_pool.va,
            2 => self.snap_pool_b2.va,
            else => self.snap_pool_b3.va,
        };
        const ref_sl = &slots[0];
        var ple_off: usize = 0;
        var gdn_conv_off: usize = 0;
        var gdn_rec_off: usize = 0;
        var qsa_ring_off: usize = 0;

        var cur_off: usize = 0;
        ple_off = cur_off;
        for (ref_sl.ple_conv_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
        gdn_conv_off = cur_off;
        for (ref_sl.gdn_conv_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
        gdn_rec_off = cur_off;
        for (ref_sl.gdn_rec_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
        qsa_ring_off = cur_off;

        var ple_idx_cur: usize = 0;
        var gdn_conv_cur: usize = 0;
        var gdn_rec_cur: usize = 0;
        var qsa_ring_cur: usize = 0;
        _ = .{ &ple_idx_cur, &gdn_conv_cur, &gdn_rec_cur, &qsa_ring_cur };

        for (slots, 0..) |*sl, si| {
            for (layers, 0..) |*lw, l| {
                const is_qsa = (lw.attn == .qsa);
                const bt_va: u64 = if (is_qsa) blk: {
                    if (kv_pager_opt.*) |*kp| {
                        const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                        break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                    }
                    break :blk 0;
                } else 0;
                out[si * num_layers + l] = .{
                    .ple_conv_state_va = if (lw.ple != null) blk: {
                        var o = ple_off;
                        for (ref_sl.ple_conv_state[0..lw.ple_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .gdn_conv_state_va = if (!is_qsa) blk: {
                        var o = gdn_conv_off;
                        for (ref_sl.gdn_conv_state[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .gdn_rec_state_va = if (!is_qsa) blk: {
                        var o = gdn_rec_off;
                        for (ref_sl.gdn_rec_state[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .qsa_block_table_va = bt_va,
                    .qsa_idx_k_ring_va = if (is_qsa) blk: {
                        var o = qsa_ring_off;
                        for (ref_sl.qsa_idx_k_ring[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                };
            }
        }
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
    force_k0_verify: bool = false,
    active_bank_slot: ?usize = null,
    active_bank: u8 = 0,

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
        var max_draft_eff: u32 = 3;
        if (std.c.getenv("HIX2_MTP_MAX_DRAFT")) |raw_md| {
            const parsed = std.fmt.parseInt(u32, std.mem.sliceTo(raw_md, 0), 10) catch 3;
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
        if (self.active_bank_slot) |abs| {
            if (abs == sl_idx) {
                self.active_bank_slot = null;
                self.active_bank = 0;
            }
        }
        if (sl_idx < self.slots.len) {
            self.slots[sl_idx].reset();
        }
        for (self.ranks) |*rr| {
            if (sl_idx < self.slots.len) {
                rr.kv_pager.freeSequence(sl_idx);
            }
        }
    }

    pub fn syncSlotBankToLive(self: *MtpRuntime, engine: anytype, sl_idx: usize) !void {
        if (self.active_bank_slot) |abs| {
            if (abs == sl_idx and self.active_bank != 0) {
                engine.stopMegaWorker();
                engine.stopVerifyMegaWorker();
                const bank = self.active_bank;
                const w: usize = @intCast(engine.tp_world);
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl_idx], bank, false, q_pipe);
                    try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
                self.active_bank = 0;
            }
        }
    }

    pub fn syncAllDirtyBankToLive(self: *MtpRuntime, engine: anytype) !void {
        if (self.active_bank_slot) |abs| {
            if (self.active_bank != 0) {
                try self.syncSlotBankToLive(engine, abs);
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

    fn submitMtpDenseW8(
        engine: anytype,
        rk: anytype,
        x_va: u64,
        w_w8: types.MtpW8Weight,
        out_va: u64,
        m_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const args = abi.Hix2Qwen4MtpDenseW8Args{
            .x_va = x_va,
            .w_u8_va = w_w8.q_u8.va,
            .w_scale_va = w_w8.row_scale.va,
            .out_va = out_va,
            .m_tokens = m_tokens,
            .n_rows = w_w8.rows,
            .k_cols = w_w8.cols,
            .pad = 0,
        };
        try engine.device.submitKernelEx(
            rk.q,
            rk.k.mtp_dense_w8a16,
            .{ (w_w8.rows + 3) / 4, (m_tokens + 3) / 4, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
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
        engine.stopMegaWorker();
        engine.stopVerifyMegaWorker();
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

        const last_off: u64 = @as(u64, m_tokens - 1) * @as(u64, HCH) * 2;
        var used_tok_pinned = true;
        var src_mode: u8 = if (target_s_vas == null) 0 else 1;
        var src_is_graphable = true;
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            try rr.kv_pager.ensureRangeAllLayers(sl_idx, pos_start, m_tokens);
            try rr.kv_pager.syncTablesToDevice(engine.device, &rr.arena);
            if (rr.tok_ids_host.host_ptr) |hp| {
                const dst: [*]u32 = @ptrCast(@alignCast(hp));
                @memcpy(dst[0..m_tokens], tokens);
            } else {
                used_tok_pinned = false;
                try rk.scratch_arena.copyIn(engine.device, rk.scratch.tok_ids, std.mem.sliceAsBytes(tokens));
            }
            try rr.prepareD2DCopyDesc(
                engine.device,
                0,
                rk.scratch.s.va + last_off,
                rr.last_s_mtp.va + @as(u64, sl_idx) * @as(u64, HCH) * 2,
                HCH * 2,
            );
            if (target_s_vas) |vas| {
                const mode_r: u8 = if (vas[r] == rr.target_s_stage.va)
                    1
                else if (vas[r] == rk.scratch.s.va)
                    2
                else
                    255;
                if (r == 0) {
                    src_mode = mode_r;
                } else if (mode_r != src_mode) {
                    src_mode = 255;
                }
                if (mode_r == 255) src_is_graphable = false;
            }
        }
        if (src_mode == 255) src_is_graphable = false;
        if (used_tok_pinned) {
            asm volatile ("sfence" ::: .{ .memory = true });
        }

        const is_stoch = (sampling.temperature > 0.0);
        const can_use_graph = engine.cfg.enable_graphs and (m_tokens <= 4) and (!is_stoch) and (out_logits_row == null) and src_is_graphable;
        var graph_replayed = false;
        var active_capture = false;
        var tp_entries: [abi.HIX2_TP_MAX_WORLD]*MtpGraphCache.Entry = undefined;
        var tp_capturing: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
        errdefer if (active_capture) {
            for (0..w) |r| {
                if (tp_capturing[r]) {
                    engine.device.endGraphCapture(engine.rankAt(r).q) catch {};
                    self.ranks[r].graph_cache.invalidate(tp_entries[r]);
                }
            }
        };

        if (can_use_graph) {
            const rk0_g = engine.rankAt(0);
            const seq_len_total_g: u32 = pos_start + m_tokens;
            const use_sparse_g: u32 = if (seq_len_total_g > eff_budget) 1 else 0;
            const span_g: u32 = if (use_sparse_g != 0) @min(seq_len_total_g, eff_budget) else seq_len_total_g;
            const can_split_g = (m_tokens <= engine.max_split_toks) and (span_g >= 128);
            const split_cnt_g: u8 = if (can_split_g)
                @intCast(forward.computeQsaNumSplits(engine.device, @intCast(rk0_g.dev_idx), rk0_g.w.sh.h_kv_local, m_tokens, span_g, 1))
            else
                0;
            const g_key: MtpGraphKey = .{
                .slot_idx = @intCast(sl_idx),
                .m_tokens = @intCast(m_tokens),
                .src_mode = src_mode,
                .do_sample_last = if (do_sample_last) 1 else 0,
                .use_sparse = @intCast(use_sparse_g),
                .split_cnt = split_cnt_g,
            };
            var all_hit = true;
            for (0..w) |r| {
                if (self.ranks[r].graph_cache.find(g_key)) |entry| {
                    tp_entries[r] = entry;
                } else {
                    all_hit = false;
                }
            }
            if (all_hit) {
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    tp_entries[r].graph.applyPatchesExWithLen(&.{pos_start}, &.{m_tokens}, &.{0.0}, 0, 0);
                    try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                }
                graph_replayed = true;
            } else {
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const gc = &self.ranks[r].graph_cache;
                    if (gc.find(g_key)) |stale| gc.invalidate(stale);
                    var hit_r = false;
                    tp_entries[r] = try gc.acquire(self.allocator, engine.device, rk.dev_idx, g_key, &hit_r);
                    try engine.device.beginGraphCapture(rk.q, &tp_entries[r].graph);
                    tp_capturing[r] = true;
                }
                active_capture = true;
            }
        }

        if (!graph_replayed) {
            var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const mw = &(rk.w.mtp.?);
                const sh = rk.w.sh;
                const h_q: u32 = sh.h_q_local;
                const h_kv: u32 = sh.h_kv_local;
                sub_out_vas[r] = rk.scratch.sub_out.va;

                const tok_ids_va: u64 = if (rr.tok_ids_host.host_ptr != null) rr.tok_ids_host.va else rk.scratch.tok_ids.va;
                const em_args = abi.Hix2Qwen4EmbedInt8Args{
                    .tok_ids_va = tok_ids_va,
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

                try submitMtpDenseW8(engine, rk, rr.norm_emb.va, mw.fc_embedding, rr.fc_emb_out.va, m_tokens, q_pipe);
                try submitMtpDenseW8(engine, rk, rr.norm_hid.va, mw.fc_hidden, rr.fc_hid_out.va, m_tokens * HC, q_par);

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
                const ba_vec_ok = ((H & 7) == 0) and (((rr.fc_hid_out.va | rr.fc_emb_out.va | rk.scratch.s.va) & 15) == 0);
                const ba_elems: u32 = if (ba_vec_ok) (tot_elems >> 3) else tot_elems;
                try engine.device.submitKernelEx(rk.q, rk.k.mtp_broadcast_add, .{ (ba_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ba), null, q_pipe);

                // MTP Layer 0 QSA
                try forward.submitHcSublayerIn(engine, rk, mw.attn_hc, m_tokens, false);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.q_proj, rk.scratch.qsa_q_gate.va, m_tokens, q_pipe);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.k_proj, rk.scratch.qsa_k.va, m_tokens, q_par);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.v_proj, rk.scratch.qsa_v.va, m_tokens, q_par);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.idx_qk, rk.scratch.qsa_idx_qk.va, m_tokens, q_par);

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
                    if (active_capture) try tp_entries[r].graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                }
                if (!(m_tokens > 4 and ((pos_start + m_tokens) % i_comp) == 0)) {
                    try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
                    if (active_capture) try tp_entries[r].graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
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
                if (active_capture) try tp_entries[r].graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "pos_start"), .pos_u32);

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
                        if (active_capture) {
                            try tp_entries[r].graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                            try tp_entries[r].graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                        }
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
                        if (active_capture) &tp_entries[r].graph else null,
                        0,
                        1,
                    );
                }

                try submitMtpDenseW8(engine, rk, rk.scratch.qsa_attn_out.va, mw.o_proj, rk.scratch.sub_out.va, m_tokens, q_pipe);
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

            // Shared expert (W8A16)
            try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.sh_gate, rk.scratch.sh_gu.va, m_tokens, q_par);
            try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.sh_up, rr.sh_up_tmp.va, m_tokens, q_par);
            const sw_n: u32 = m_tokens * sh_inter_loc;
            const sw_args = abi.Hix2Qwen4MtpSwigluArgs{
                .gate_va = rk.scratch.sh_gu.va,
                .up_va = rr.sh_up_tmp.va,
                .out_va = rk.scratch.sh_gu.va,
                .n_elems = sw_n,
                .pad = 0,
            };
            const sw_vec_ok = ((sw_n & 3) == 0) and (((rk.scratch.sh_gu.va | rr.sh_up_tmp.va) & 7) == 0);
            const sw_threads: u32 = if (sw_vec_ok) (sw_n >> 2) else sw_n;
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_swiglu, .{ (sw_threads + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, q_pipe);
            try submitMtpDenseW8(engine, rk, rk.scratch.sh_gu.va, mw.sh_down, rk.scratch.sh_out.va, m_tokens, q_pipe);

            // Routed experts (W8A16)
            const gu_args = abi.Hix2Qwen4MtpMoeGateUpW8Args{
                .x_va = rk.scratch.blk_in.va,
                .w13_u8_va = mw.experts_w13.q_u8.va,
                .w13_scale_va = mw.experts_w13.row_scale.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .hidden_size = H,
                .inter_size = inter_loc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_moe_gate_up_w8a16, .{ (inter_loc + 1) / 2, m_tokens * top_k, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gu_args), null, q_par);
            const dn_args = abi.Hix2Qwen4MtpMoeDownW8Args{
                .x_va = rk.scratch.gu.va,
                .w2_u8_va = mw.experts_w2.q_u8.va,
                .w2_scale_va = mw.experts_w2.row_scale.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.r_out.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .hidden_size = H,
                .inter_size = inter_loc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_moe_down_w8a16, .{ (H + 1) / 2, m_tokens * top_k, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dn_args), null, q_pipe);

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

            var all_q4_lm = (!is_stoch);
            for (0..w) |r| {
                if (engine.rankAt(r).w.mtp.?.lm_head_q4 == null) {
                    all_q4_lm = false;
                    break;
                }
            }

            // Save last token's multi_hidden for chained speculative steps & optionally compute logits.
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const mw = &(rk.w.mtp.?);
                try rr.launchD2DCopySlot(engine.device, rk.q, rk.k.batch_copy_u32, 0, HCH * 2, q_pipe);
                if (do_sample_last) {
                    try forward.submitHcDownUpFrom(engine, rk, rk.scratch.s_hat.va + last_off, mw.final_hc.down.va, 0, mw.final_hc.up.va, rk.scratch.final_h.va, 1);
                    if (!all_q4_lm) {
                        try forward.submitV5Dense(engine, rk, rk.scratch.final_h.va, rk.w.lm_head, rk.scratch.logits.va, 1, rk.w.sh.vocab_local, true);
                    }
                } else if (!active_capture) {
                    try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }

            if (!do_sample_last) {
                if (active_capture) {
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        try engine.device.endGraphCapture(rk.q);
                        tp_capturing[r] = false;
                        tp_entries[r].graph.applyPatchesExWithLen(&.{pos_start}, &.{m_tokens}, &.{0.0}, 0, 0);
                        try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                    }
                    active_capture = false;
                }
            } else if (all_q4_lm) {
                if (w == 1) {
                    const rk = engine.rankAt(0);
                    const rr = &self.ranks[0];
                    const q4 = rk.w.mtp.?.lm_head_q4.?;
                    const n_parts: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (q4.vocab_local + 255) / 256));
                    const out_tok_va = if (rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else engine.stepOutTokVa(0, rk);
                    const q_args = abi.Hix2Qwen4MtpQ4LmArgmaxArgs{
                        .x_va = rk.scratch.final_h.va,
                        .w_q4_va = q4.w_q4.va,
                        .w_scale_va = q4.w_scale.va,
                        .part_val_va = rr.q4_part_val.va,
                        .part_idx_va = rr.q4_part_idx.va,
                        .vocab_local = q4.vocab_local,
                        .hidden_size = q4.hidden_size,
                        .col_off = q4.col_off,
                        .seed = abi.HIX2_SEED_COL,
                        .rot_in = q4.rot_in,
                        .pad = 0,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.mtp_q4_lm_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), null, q_pipe);
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rr.q4_part_val.va,
                        .part_idx_va = rr.q4_part_idx.va,
                        .out_tok_va = out_tok_va,
                        .out_val_va = 0,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, q_pipe);
                    if (active_capture) {
                        try engine.device.endGraphCapture(rk.q);
                        tp_capturing[0] = false;
                        active_capture = false;
                        tp_entries[0].graph.applyPatchesExWithLen(&.{pos_start}, &.{m_tokens}, &.{0.0}, 0, 0);
                        try engine.device.replayGraph(rk.q, &tp_entries[0].graph, rk.sig);
                    } else {
                        try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                    }
                } else {
                    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
                    var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        const rr = &self.ranks[r];
                        const q4 = rk.w.mtp.?.lm_head_q4.?;
                        const n_parts_tp: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (q4.vocab_local + 255) / 256));
                        val_vas[r] = rk.scratch.argmax_tp_val.va;
                        idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                        out_tok_vas[r] = if (r == 0 and rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else engine.stepOutTokVa(r, rk);
                        vocab_offs[r] = rk.w.sh.vocab_start;
                        tp_sigs_val[r] = rk.sig.*;
                        const q_args = abi.Hix2Qwen4MtpQ4LmArgmaxArgs{
                            .x_va = rk.scratch.final_h.va,
                            .w_q4_va = q4.w_q4.va,
                            .w_scale_va = q4.w_scale.va,
                            .part_val_va = rr.q4_part_val.va,
                            .part_idx_va = rr.q4_part_idx.va,
                            .vocab_local = q4.vocab_local,
                            .hidden_size = q4.hidden_size,
                            .col_off = q4.col_off,
                            .seed = abi.HIX2_SEED_COL,
                            .rot_in = q4.rot_in,
                            .pad = 0,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.mtp_q4_lm_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), null, q_pipe);
                        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                            .part_val_va = rr.q4_part_val.va,
                            .part_idx_va = rr.q4_part_idx.va,
                            .out_tok_va = rk.scratch.argmax_tp_idx.va,
                            .out_val_va = rk.scratch.argmax_tp_val.va,
                            .num_parts = n_parts_tp,
                            .pad = 0,
                        };
                        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, q_pipe);
                    }
                    if (active_capture) {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], null);
                        for (0..w) |r| {
                            const rk = engine.rankAt(r);
                            try engine.device.endGraphCapture(rk.q);
                            tp_capturing[r] = false;
                            tp_entries[r].graph.applyPatchesExWithLen(&.{pos_start}, &.{m_tokens}, &.{0.0}, 0, 0);
                            try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                        }
                        active_capture = false;
                    } else {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], tp_sigs_val[0..w]);
                    }
                }
            } else if (!is_stoch) {
                if (w == 1) {
                    const rk = engine.rankAt(0);
                    const rr = &self.ranks[0];
                    const use_two_stage = (vocab_size >= 4096);
                    const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
                    const out_tok_va = if (rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else engine.stepOutTokVa(0, rk);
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
                    if (active_capture) {
                        try engine.device.endGraphCapture(rk.q);
                        tp_capturing[0] = false;
                        active_capture = false;
                        tp_entries[0].graph.applyPatchesExWithLen(&.{pos_start}, &.{m_tokens}, &.{0.0}, 0, 0);
                        try engine.device.replayGraph(rk.q, &tp_entries[0].graph, rk.sig);
                    } else {
                        try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                    }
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
                        val_vas[r] = rk.scratch.argmax_tp_val.va;
                        idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                        out_tok_vas[r] = if (r == 0 and rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else engine.stepOutTokVa(r, rk);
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
                    if (active_capture) {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], null);
                        for (0..w) |r| {
                            const rk = engine.rankAt(r);
                            try engine.device.endGraphCapture(rk.q);
                            tp_capturing[r] = false;
                            tp_entries[r].graph.applyPatchesExWithLen(&.{pos_start}, &.{m_tokens}, &.{0.0}, 0, 0);
                            try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                        }
                        active_capture = false;
                    } else {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], tp_sigs_val[0..w]);
                    }
                }
            }
        }

        _ = inter_full;

        if (!do_sample_last) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            return 0;
        }

        // Greedy GPU argmax vs stochastic host logits readback
        if (!is_stoch) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            var tok_out: u32 = 0;
            const rk0 = engine.rankAt(0);
            const rr0 = &self.ranks[0];
            if (rr0.out_tok_host.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                tok_out = std.mem.readInt(u32, hp[0..4], .little);
                return tok_out;
            }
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
            if (src_tok_off == 0) {
                vas[r] = rk.scratch.s.va;
            } else {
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
            if (self.active_bank_slot) |abs| {
                if (abs == sl.slot_idx) self.active_bank = 0;
            }
            for (self.ranks) |*rr| rr.kv_pager.freeSequence(sl.slot_idx);
        }
        if (self.force_k0_verify and engine.verify_mega_worker != null and engine.cfg.enable_megakernel and engine.tp_world == 1) {
            return;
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
        ms.cooldown_pending = 0;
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
        const k0_verify = self.force_k0_verify and
            engine.cfg.enable_megakernel and
            engine.verify_mega_worker != null and
            engine.tp_world == 1;
        const can_continue_cooldown = (ms.cooldown_pending > 0 and ms.synced_pos + ms.cooldown_pending == sl.processed_pos);
        if (!k0_verify and !can_continue_cooldown and (ms.synced_pos != sl.processed_pos or !ms.next_draft_valid)) return false;

        const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
        const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
        const max_room: usize = @min(rem_toks, rem_seq);
        const can_k0_verify_tail = (!k0_verify and
            max_room == 1 and
            engine.tp_world == 1 and
            engine.cfg.enable_megakernel and
            engine.verify_mega_worker != null and
            engine.cfg.max_chunk >= 1 and
            engine.w.mc.quant_format == .hi2_v5_0 and
            engine.w.mc.num_experts_per_tok <= 8 and
            engine.w.expert_pager == null and
            engine.qsa_ws == null and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0);
        if (max_room == 0 or (!k0_verify and max_room <= 1 and !can_k0_verify_tail) or sl.processed_pos + MAX_VERIFY_ROWS + 2 >= engine.cfg.max_seq_len) return false;

        const k_draft: usize = if (k0_verify or max_room <= 1)
            0
        else blk: {
            const k_sched = ms.sched.stepSelectK(1);
            break :blk @min(@as(usize, k_sched), @min(max_room - 1, MAX_MTP_DRAFT));
        };
        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_stoch) try self.ensureStochasticHostBuffers(vocab_size);

        if (k_draft == 0 and !k0_verify and !can_k0_verify_tail) {
            const pos_before = sl.processed_pos;
            if (engine.kv_pager) |_| {
                const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (pos_before + 1 + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) return false;
                }
                try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, 1);
            }
            const prev_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
            var out_tok: [1]u32 = .{0};
            const use_solo_mega_cd = (w == 1 and
                engine.cfg.enable_megakernel and
                engine.mega_worker != null and
                engine.w.mc.quant_format == .hi2_v5_0 and
                engine.w.expert_pager == null);

            if (use_solo_mega_cd) {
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
                    const HCH: usize = @as(usize, engine.w.mc.hc_count) * @as(usize, engine.w.mc.hidden_size);
                    const rk0 = engine.rankAt(0);
                    const rr0 = &self.ranks[0];
                    const pend_idx: usize = ms.cooldown_pending;
                    const copy_q = rr0.cd_q orelse blk_cq: {
                        engine.stopMegaWorker();
                        break :blk_cq rk0.q;
                    };
                    try rr0.submitD2DCopy(
                        engine.device,
                        copy_q,
                        rk0.k.batch_copy_u32,
                        2,
                        rk0.scratch.s.va,
                        rr0.cooldown_s[sl.slot_idx].va + pend_idx * HCH * 2,
                        HCH * 2,
                        q_pipe,
                    );
                    if (rr0.cd_q != null) {
                        if (rr0.cd_sig) |*cs| {
                            try engine.device.submitBarrier(copy_q, &.{}, cs);
                            try engine.device.waitSignal(copy_q, cs, 10_000_000_000);
                        }
                    }
                    ms.cooldown_pending += 1;
                    ms.next_draft_valid = false;
                    const flush_cap: usize = @min(COOLDOWN_S_CAP, @max(@as(usize, 1), engine.cfg.max_chunk));
                    if (ms.cooldown_pending >= flush_cap) {
                        const n_pend: usize = ms.cooldown_pending;
                        const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
                        const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                        const d0 = try self.mtpForwardTokens(
                            engine,
                            sl.slot_idx,
                            tok_slice,
                            &[_]u64{rr0.cooldown_s[sl.slot_idx].va},
                            @intCast(ms.synced_pos),
                            true,
                            sl.sampling,
                            out_lg,
                        );
                        ms.synced_pos += n_pend;
                        ms.cooldown_pending = 0;
                        ms.first_draft_tok = d0;
                        ms.next_draft_valid = true;
                    }
                } else {
                    ms.reset();
                }
                return true;
            }

            // Non-megakernel or TP fallback: sync MTP every step.
            if (ms.cooldown_pending > 0) {
                const n_pend: usize = ms.cooldown_pending;
                const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
                var cd_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| cd_vas[r] = self.ranks[r].cooldown_s[sl.slot_idx].va;
                _ = try self.mtpForwardTokens(engine, sl.slot_idx, tok_slice, cd_vas[0..w], @intCast(ms.synced_pos), false, sl.sampling, null);
                ms.synced_pos += n_pend;
                ms.cooldown_pending = 0;
            }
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
                const vas = try self.stageTargetSFromScratch(engine, 0, 1);
                const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                const d0 = try self.mtpForwardTokens(
                    engine,
                    sl.slot_idx,
                    &[_]u32{next_tok},
                    vas[0..w],
                    @intCast(pos_before),
                    true,
                    sl.sampling,
                    out_lg,
                );
                ms.synced_pos = pos_before + 1;
                ms.first_draft_tok = d0;
                ms.next_draft_valid = true;
            } else {
                ms.reset();
            }
            return true;
        }

        if (ms.cooldown_pending > 0 and !k0_verify and !can_k0_verify_tail) {
            const n_pend: usize = ms.cooldown_pending;
            const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
            const out_lg_cd: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
            var cd_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| cd_vas[r] = self.ranks[r].cooldown_s[sl.slot_idx].va;
            const d0_cd = try self.mtpForwardTokens(
                engine,
                sl.slot_idx,
                tok_slice,
                cd_vas[0..w],
                @intCast(ms.synced_pos),
                true,
                sl.sampling,
                out_lg_cd,
            );
            ms.synced_pos += n_pend;
            ms.cooldown_pending = 0;
            ms.first_draft_tok = d0_cd;
            ms.next_draft_valid = true;
        }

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
            }
        }

        // 2. Collect `k_draft` speculative tokens (`d_0` already ready; chain `d_1 .. d_{k-1}`).
        var draft_toks: [MAX_MTP_DRAFT]u32 = @splat(0);
        if (k_draft > 0) draft_toks[0] = ms.first_draft_tok;
        if (k_draft > 1) {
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

        const use_verify_mega: bool = (w == 1 and
            engine.cfg.enable_megakernel and
            engine.verify_mega_worker != null and
            engine.cfg.max_chunk >= ver_n and
            ver_n >= (if (k0_verify or can_k0_verify_tail) @as(usize, 1) else @as(usize, 2)) and
            ver_n <= abi.HIX2_QWEN4_VERIFY_MAX_M and
            engine.w.mc.quant_format == .hi2_v5_0 and
            engine.w.mc.num_experts_per_tok <= 8 and
            engine.w.expert_pager == null and
            engine.qsa_ws == null and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0);

        var ver_in: [MAX_VERIFY_ROWS]u32 = undefined;
        ver_in[0] = sl.history.items[sl.history.items.len - 1];
        @memcpy(ver_in[1..ver_n], draft_toks[0..k_draft]);

        const orig_hist_len = sl.history.items.len;
        try sl.history.appendSlice(engine.allocator, draft_toks[0..k_draft]);
        errdefer sl.history.items.len = orig_hist_len;

        var t_after_save: i128 = 0;
        var t_after_vfwd: i128 = 0;
        var t_after_vhead: i128 = 0;
        var t_after_rerun: i128 = 0;
        var v_cycles: u64 = 0;
        var prof_bb: u8 = 0;
        var ver_preds: [MAX_VERIFY_ROWS]u32 = @splat(0);
        var n_accepted: usize = 0;
        var bonus_or_fix_tok: u32 = 0;
        var commit_n: usize = 1;
        var target_s_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;

        if (use_verify_mega) {
            if (self.active_bank_slot) |abs| {
                if (abs != sl.slot_idx) {
                    try self.syncSlotBankToLive(engine, abs);
                }
            }
            self.active_bank_slot = sl.slot_idx;
            const base_bank = self.active_bank;
            prof_bb = base_bank;

            t_after_save = if (prof_mtp) util.common.nowNs() else 0;

            const mc = &engine.w.mc;
            if (engine.kv_pager) |*kp| {
                try kp.syncTablesToDevice(engine.device, &engine.state_arena);
            }

            const ng_eos: u32 = mc.eos_token_id orelse mc.eosTokenSlice()[0];
            const ple_dim: usize = mc.ple_embed_dim;
            const ple_e_stride: usize = types.pleEStrideBytes(ver_n, ple_dim);
            var ple_buf_idx: u32 = 0;
            var ple_async_active = false;
            defer if (ple_async_active) {
                engine.ple_worker.waitDone() catch {};
            };

            if (engine.w.num_ple_layers > 0) {
                if (engine.ple_worker.use_async) {
                    const buf_idx = engine.ple_buf_idx;
                    engine.ple_buf_idx ^= 1;
                    ple_buf_idx = buf_idx;
                    engine.batch_ple_slices[0] = .{
                        .history_ptr = sl.history.items.ptr,
                        .history_len = sl.history.items.len,
                        .pos_start = @intCast(pos_before),
                        .tok_off = 0,
                        .len = @intCast(ver_n),
                    };
                    try engine.ple_worker.startJob(buf_idx, @intCast(ver_n), ple_e_stride, ng_eos, engine.batch_ple_slices[0..1]);
                    ple_async_active = true;
                } else {
                    const rid_stride: usize = @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
                    var n_disk: usize = 0;
                    for (engine.w.layers) |*lw| {
                        const pw = if (lw.ple) |*p| p else continue;
                        const n_ng_heads: usize = pw.ngram_offsets.len;
                        const rids_slice = engine.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. ver_n * n_ng_heads];
                        const e_slice = engine.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. ver_n * ple_dim];
                        try ngram.computeNgramRowIdsFromHistory(
                            sl.history.items,
                            @intCast(pos_before),
                            @intCast(ver_n),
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
                                engine.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                                n_disk += 1;
                            },
                        }
                    }
                    if (n_disk > 0) try engine.disk_ple_reader.?.gatherManyToF16(engine.disk_ple_jobs[0..n_disk]);
                    const up_bytes = (engine.w.num_ple_layers - 1) * ple_e_stride + ver_n * ple_dim * 2;
                    try engine.scratch_arena.copyIn(engine.device, engine.scratch.ple_e, std.mem.sliceAsBytes(engine.host_ngram_f16)[0..up_bytes]);
                }
            }

            engine.stopMegaWorker();
            try engine.drainInflightPrefill();

            const vmw = &(engine.verify_mega_worker.?);
            var toks4: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32 = @splat(0);
            @memcpy(toks4[0..ver_n], ver_in[0..ver_n]);
            const use_sparse: bool = (pos_before + ver_n > mc.indexer_budget);
            const t_mega_prof0: u64 = if (engine.prof != null) prof_mod.nowMonotonicNs() else 0;
            const vres_mega = try vmw.runOnceStep(
                @intCast(ver_n),
                @intCast(sl.slot_idx),
                @intCast(pos_before),
                base_bank,
                use_sparse,
                is_stoch,
                @backingInt(engine.cfg.kv_mode),
                ple_buf_idx,
                mc.final_logit_softcapping,
                toks4,
            );
            v_cycles = vres_mega.cycles;
            engine.total_megakernel_steps += 1;
            var ple_ns_mega: u64 = 0;
            if (ple_async_active) {
                const t_ple0: u64 = if (engine.prof != null) prof_mod.nowMonotonicNs() else 0;
                try engine.ple_worker.waitDone();
                if (engine.prof != null) ple_ns_mega = prof_mod.nowMonotonicNs() -| t_ple0;
                ple_async_active = false;
            }
            if (engine.prof) |p| {
                const t_mega_now = prof_mod.nowMonotonicNs();
                p.recordStepEx(t_mega_now -| t_mega_prof0, v_cycles, 1, 0, 0, true, false, false, ple_ns_mega);
            }
            t_after_vfwd = if (prof_mtp) util.common.nowNs() else 0;

            if (!is_stoch) {
                for (0..ver_n) |ti| ver_preds[ti] = vres_mega.preds[ti];
                var acc: usize = 0;
                while (acc < k_draft) : (acc += 1) {
                    if (ver_preds[acc] != draft_toks[acc]) break;
                }
                n_accepted = acc;
                bonus_or_fix_tok = ver_preds[n_accepted];
            } else {
                const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
                try self.copyVerifyLogits(engine, t_logits, @intCast(ver_n));
                const vres = try spec.verifyStochasticF32WithScratch(
                    self.allocator,
                    &self.verify_scratch,
                    draft_toks[0..k_draft],
                    self.draft_logits_host[0 .. k_draft * vocab_size],
                    t_logits,
                    vocab_size,
                    mc.final_logit_softcapping,
                    @floatCast(sl.sampling.temperature),
                    sl.sampling.top_k,
                    @floatCast(sl.sampling.top_p),
                    &self.prng_state,
                );
                n_accepted = vres.n_accepted;
                bonus_or_fix_tok = vres.bonus_or_fix_tok;
            }

            commit_n = n_accepted + 1;
            t_after_vhead = if (prof_mtp) util.common.nowNs() else 0;
            if (k_draft > 0) {
                engine.total_spec_steps += 1;
                engine.total_spec_proposed += k_draft;
                engine.total_spec_accepted += n_accepted;
                if (engine.prof) |p| p.onSpecStep(sl.req_id, k_draft, n_accepted);
                ms.sched.observe(@intCast(n_accepted), @intCast(k_draft));
            }

            // Capture committed S[pos_before .. pos_before+commit_n) before any optional t=2 replay overwrites scratch.s.
            if (!k0_verify and !can_k0_verify_tail) {
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
            }
            sl.processed_pos = pos_before + commit_n;

            if (commit_n < ver_n) {
                engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
            }
            self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % abi.HIX2_QWEN4_VERIFY_BANKS);
            sl.history.items.len = orig_hist_len;
            t_after_rerun = if (prof_mtp) util.common.nowNs() else 0;
        } else {
            const mc = &engine.w.mc;
            const use_banked_verify: bool = (ver_n <= abi.HIX2_QWEN4_VERIFY_BANKS and
                engine.w.expert_pager == null and
                engine.qsa_ws == null and
                sl.mrope_pos.len == 0 and
                sl.vis_emb.len == 0 and
                sl.rope_delta == 0 and
                (engine.w.num_ple_layers == 0 or (mc.ple_conv_kernel_size -| 1) * @max(@as(u32, 1), mc.ngram_size) <= 16) and
                mc.indexer_compress_ratio <= 16);

            var base_bank: u8 = 0;
            var snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0));
            if (use_banked_verify) {
                if (self.active_bank_slot) |abs| {
                    if (abs != sl.slot_idx) {
                        try self.syncSlotBankToLive(engine, abs);
                    }
                }
                self.active_bank_slot = sl.slot_idx;
                base_bank = self.active_bank;
                prof_bb = base_bank;
                for (0..w) |r| {
                    const rr = &self.ranks[r];
                    snap_pool_vas[r] = .{ rr.snap_pool.va, rr.snap_pool_b2.va, rr.snap_pool_b3.va, 0, 0, 0, 0 };
                }
            } else {
                try self.syncSlotBankToLive(engine, sl.slot_idx);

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
            }

            t_after_save = if (prof_mtp) util.common.nowNs() else 0;

            // 5. Target batched forward over `ver_in = [last_tok, d_0 .. d_{k_draft-1}]`.
            engine.mtp_capture_sync = true;
            defer engine.mtp_capture_sync = false;
            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = ver_in[0..ver_n],
                .pos_start = @intCast(pos_before),
                .do_sample = false,
                .sampling = sl.sampling,
            };
            var v_preds_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var v_final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var v_logits_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var v_ap_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var v_ap_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var v_tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var v_tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| {
                const rr = &self.ranks[r];
                v_preds_vas[r] = if (r == 0 and rr.verify_preds_host.host_ptr != null) rr.verify_preds_host.va else rr.verify_preds.va;
                v_final_h_vas[r] = rr.verify_final_h.va;
                v_logits_vas[r] = rr.verify_logits.va;
                v_ap_val_vas[r] = rr.verify_argmax_val.va;
                v_ap_idx_vas[r] = rr.verify_argmax_idx.va;
                v_tp_val_vas[r] = rr.verify_tp_val.va;
                v_tp_idx_vas[r] = rr.verify_tp_idx.va;
            }
            try forward.forwardBatchVerify(engine, engine.batch_items[0..1], .{
                .need_full_logits = is_stoch,
                .preds_vas = v_preds_vas,
                .final_h_vas = v_final_h_vas,
                .logits_vas = v_logits_vas,
                .argmax_part_val_vas = v_ap_val_vas,
                .argmax_part_idx_vas = v_ap_idx_vas,
                .tp_val_vas = v_tp_val_vas,
                .tp_idx_vas = v_tp_idx_vas,
                .base_bank = base_bank,
                .num_banks = if (use_banked_verify) abi.HIX2_QWEN4_VERIFY_BANKS else 0,
                .snap_pool_vas = snap_pool_vas,
            });
            t_after_vfwd = if (prof_mtp) util.common.nowNs() else 0;

            // 6. Read verified predictions / logits and verify losslessly.
            if (!is_stoch) {
                const rr0 = &self.ranks[0];
                if (rr0.verify_preds_host.host_ptr) |hp| {
                    asm volatile ("lfence" ::: .{ .memory = true });
                    const p_ptr: [*]const u32 = @ptrCast(@alignCast(hp));
                    @memcpy(ver_preds[0..ver_n], p_ptr[0..ver_n]);
                } else {
                    try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(ver_preds[0..ver_n]), .{
                        .va = rr0.verify_preds.va,
                        .offset = rr0.verify_preds.offset,
                        .size = ver_n * 4,
                    });
                }
                var acc: usize = 0;
                while (acc < k_draft) : (acc += 1) {
                    if (ver_preds[acc] != draft_toks[acc]) break;
                }
                n_accepted = acc;
                bonus_or_fix_tok = ver_preds[n_accepted];
            } else {
                const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
                try self.copyVerifyLogits(engine, t_logits, @intCast(ver_n));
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

            commit_n = n_accepted + 1;
            t_after_vhead = if (prof_mtp) util.common.nowNs() else 0;
            if (k_draft > 0) {
                engine.total_spec_steps += 1;
                engine.total_spec_proposed += k_draft;
                engine.total_spec_accepted += n_accepted;
                if (engine.prof) |p| p.onSpecStep(sl.req_id, k_draft, n_accepted);
                ms.sched.observe(@intCast(n_accepted), @intCast(k_draft));
            }

            // 7. Commit or rollback target state + capture committed target hidden states `S[pos_before .. pos_before+commit_n)`.
            if (use_banked_verify) {
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
                sl.processed_pos = pos_before + commit_n;
                if (commit_n < ver_n) {
                    engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
                }
                self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % abi.HIX2_QWEN4_VERIFY_BANKS);
            } else if (commit_n == ver_n) {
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
                var dummy_out: [1]u32 = .{0};
                try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
                sl.processed_pos = pos_before + commit_n;
            }
            sl.history.items.len = orig_hist_len;
            t_after_rerun = if (prof_mtp) util.common.nowNs() else 0;
        }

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
            }
        }
        for (self.ranks) |*rr| rr.kv_pager.truncateSequence(sl.slot_idx, pos_before);

        if (sl.in_use and sl.req_id == saved_req_id) {
            if (!k0_verify and !can_k0_verify_tail) {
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
                        "[MTP_PROF] k={d} acc={d} bb={d} cyc_ms={d:.2} in0={d} p0={d} p1={d} draft={d:.2}ms save={d:.2}ms vfwd={d:.2}ms vhead={d:.2}ms rerun={d:.2}ms post={d:.2}ms tot={d:.2}ms\n",
                        .{
                            k_draft,
                            n_accepted,
                            prof_bb,
                            @as(f64, @floatFromInt(v_cycles)) / 100_000.0,
                            ver_in[0],
                            ver_preds[0],
                            ver_preds[1],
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
            } else if (can_k0_verify_tail) {
                ms.next_draft_valid = false;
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
