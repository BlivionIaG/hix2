const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const cfg = @import("../model/inkling2/config.zig").Inkling2Config;
const decode = @import("../model/inkling2/decode.zig");
const decode_test = @import("../model/inkling2/decode_test.zig");
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const PagerMod = @import("../model/inkling2/kv_conv_pager.zig");
const vision = @import("../model/inkling2/vision.zig");
const p2p_tp = @import("../sched/p2p_tp.zig");
const qwen4_runner = @import("../model/qwen4/runner.zig");
const qwen4_pack = @import("../model/qwen4/pack.zig");
const qwen4_pack_test = @import("../model/qwen4/pack_test.zig");

const nowNs = util.common.nowNs;

fn seedMultiSeqForGraph(m: *decode.MegaModel, kv_mode: PagerMod.KvCacheMode, pos0: []const u32) !void {
    try m.resetAllSeqsForKvMode(kv_mode);
    for (pos0, 0..) |p0, sid| {
        try m.pager.ensureRangeAllVisits(sid, 0, p0 + 32);
    }
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try decode_test.seedKvPoolsBounded(m, kv_mode);
    try m.resetConvAndBarriers();
}

fn collectInkling2Batch(
    allocator: std.mem.Allocator,
    eng: *continuous_batch.ContinuousBatchEngine,
    prompts: []const []const u32,
    gen_len: u32,
) ![][]u32 {
    const n = prompts.len;
    const ids = try allocator.alloc(u64, n);
    defer allocator.free(ids);
    const outs = try allocator.alloc(std.ArrayList(u32), n);
    defer allocator.free(outs);
    for (0..n) |i| {
        outs[i] = std.ArrayList(u32).empty;
        ids[i] = try eng.enqueue(prompts[i], &.{}, .{ .max_tokens = gen_len, .temperature = 0.0 }, null);
    }
    errdefer for (outs) |*o| o.deinit(allocator);

    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            for (0..n) |i| {
                if (d.req_id == ids[i]) try outs[i].append(allocator, d.token_id);
            }
        }
    }

    const res = try allocator.alloc([]u32, n);
    errdefer {
        for (res) |r| allocator.free(r);
        allocator.free(res);
    }
    for (0..n) |i| {
        res[i] = try outs[i].toOwnedSlice(allocator);
    }
    return res;
}

fn freeTokMatrix(allocator: std.mem.Allocator, mat: [][]u32) void {
    for (mat) |row| allocator.free(row);
    allocator.free(mat);
}

fn runQwen4Single(
    allocator: std.mem.Allocator,
    eng: *qwen4_runner.Qwen4Engine,
    prompt: []const u32,
    sampling: util.sampling.SamplingParams,
) ![]u32 {
    var out_list = std.ArrayList(u32).empty;
    errdefer out_list.deinit(allocator);
    const id = try eng.enqueue(prompt, &.{}, sampling, null);
    var done = false;
    var guard: usize = 0;
    while (!done) {
        if (guard > 8192) return error.Timeout;
        guard += 1;
        _ = try eng.step();
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == id) {
                if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > out_list.items.len) {
                    try out_list.append(allocator, d.token_id);
                }
                if (d.finished) done = true;
            }
        }
    }
    return out_list.toOwnedSlice(allocator);
}

fn runQwen4Batch(
    allocator: std.mem.Allocator,
    eng: *qwen4_runner.Qwen4Engine,
    prompts: []const []const u32,
    samplings: []const util.sampling.SamplingParams,
) ![][]u32 {
    const n = prompts.len;
    const ids = try allocator.alloc(u64, n);
    defer allocator.free(ids);
    const done = try allocator.alloc(bool, n);
    defer allocator.free(done);
    @memset(done, false);

    const outs = try allocator.alloc(std.ArrayList(u32), n);
    defer allocator.free(outs);
    for (0..n) |i| {
        outs[i] = std.ArrayList(u32).empty;
        ids[i] = try eng.enqueue(prompts[i], &.{}, samplings[i], null);
    }
    errdefer for (outs) |*o| o.deinit(allocator);

    var guard: usize = 0;
    while (true) {
        var all_done = true;
        for (done) |d| {
            if (!d) {
                all_done = false;
                break;
            }
        }
        if (all_done) break;
        if (guard > 8192) return error.Timeout;
        guard += 1;

        _ = try eng.step();
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            for (0..n) |i| {
                if (d.req_id == ids[i]) {
                    if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > outs[i].items.len) {
                        try outs[i].append(allocator, d.token_id);
                    }
                    if (d.finished) done[i] = true;
                }
            }
        }
    }

    const res = try allocator.alloc([]u32, n);
    for (0..n) |i| {
        res[i] = try outs[i].toOwnedSlice(allocator);
    }
    return res;
}

fn cleanupTmpDir(allocator: std.mem.Allocator, tmp_dir: []const u8) void {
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

pub fn runGraphsTestSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_ids: []const u32,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    out: anytype,
) !void {
    // 1. Inkling2 single-GPU eager vs graph parity (B=1,4,8; fp16 & i8; greedy & stochastic)
    {
        var model = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, 8, 512, 1024);
        defer model.deinit();
        var ws = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &model, 8);
        defer ws.deinit(device);

        const Case = struct {
            label: []const u8,
            b: usize,
            kv: PagerMod.KvCacheMode,
            dm: u32,
            stochastic: bool,
        };
        const cases = [_]Case{
            .{ .label = "B1_fp16_greedy", .b = 1, .kv = .fp16, .dm = abi.HIX2_DENSE_MODE_FP16, .stochastic = false },
            .{ .label = "B4_w8a16_i8_greedy_splitcross", .b = 4, .kv = .int8_per32, .dm = abi.HIX2_DENSE_MODE_W8A16, .stochastic = false },
            .{ .label = "B4_w8a16_i8_stochastic", .b = 4, .kv = .int8_per32, .dm = abi.HIX2_DENSE_MODE_W8A16, .stochastic = true },
            .{ .label = "B8_fp16_stochastic", .b = 8, .kv = .fp16, .dm = abi.HIX2_DENSE_MODE_FP16, .stochastic = true },
        };

        const steps: usize = 12;
        for (cases) |tc| {
            var pos0: [8]u32 = undefined;
            var sids: [8]u32 = undefined;
            var sps: [8]prefill.SamplingParams = undefined;
            for (0..tc.b) |bi| {
                pos0[bi] = @intCast(250 + bi * 2); // crosses 256 split-KV boundary on B4/B8
                sids[bi] = @intCast(bi);
                sps[bi] = if (tc.stochastic)
                    .{ .max_tokens = steps, .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 12345 + @as(u64, bi) }
                else
                    .{ .max_tokens = steps, .temperature = 0.0 };
            }

            var ref_toks: [steps][8]u32 = undefined;
            try seedMultiSeqForGraph(&model, tc.kv, pos0[0..tc.b]);
            ws.enable_graphs = false;
            {
                var cur_toks: [8]u32 = undefined;
                var cur_pos: [8]u32 = undefined;
                var out_t: [8]u32 = undefined;
                for (0..tc.b) |bi| {
                    cur_toks[bi] = @intCast(42 + bi * 13);
                    cur_pos[bi] = pos0[bi];
                }
                for (0..steps) |st| {
                    try batched_decode.runBatchedDecodeStepWithSampling(
                        &model,
                        &ws,
                        q,
                        sig,
                        bk,
                        tc.kv,
                        tc.dm,
                        cur_toks[0..tc.b],
                        cur_pos[0..tc.b],
                        sids[0..tc.b],
                        0,
                        sps[0..tc.b],
                        out_t[0..tc.b],
                        null,
                    );
                    for (0..tc.b) |bi| {
                        ref_toks[st][bi] = out_t[bi];
                        cur_toks[bi] = out_t[bi];
                        cur_pos[bi] += 1;
                    }
                }
            }

            const caps0 = ws.graph_captures;
            const hits0 = ws.graph_hits;
            try seedMultiSeqForGraph(&model, tc.kv, pos0[0..tc.b]);
            ws.enable_graphs = true;
            {
                var cur_toks: [8]u32 = undefined;
                var cur_pos: [8]u32 = undefined;
                var out_t: [8]u32 = undefined;
                for (0..tc.b) |bi| {
                    cur_toks[bi] = @intCast(42 + bi * 13);
                    cur_pos[bi] = pos0[bi];
                }
                for (0..steps) |st| {
                    try batched_decode.runBatchedDecodeStepWithSampling(
                        &model,
                        &ws,
                        q,
                        sig,
                        bk,
                        tc.kv,
                        tc.dm,
                        cur_toks[0..tc.b],
                        cur_pos[0..tc.b],
                        sids[0..tc.b],
                        0,
                        sps[0..tc.b],
                        out_t[0..tc.b],
                        null,
                    );
                    for (0..tc.b) |bi| {
                        if (out_t[bi] != ref_toks[st][bi]) {
                            try out.print("[FAIL] graphs_inkling2 ({s} st={d} bi={d}): eager={d} graph={d}\n", .{
                                tc.label, st, bi, ref_toks[st][bi], out_t[bi],
                            });
                            return error.VerificationFailed;
                        }
                        cur_toks[bi] = out_t[bi];
                        cur_pos[bi] += 1;
                    }
                }
            }
            const d_caps = ws.graph_captures - caps0;
            const d_hits = ws.graph_hits - hits0;
            if (d_caps == 0 or d_hits == 0) {
                try out.print("[FAIL] graphs_inkling2 ({s}): captures={d} hits={d}\n", .{ tc.label, d_caps, d_hits });
                return error.VerificationFailed;
            }
            try out.print("[PASS] graphs_inkling2 ({s}): {d}x{d} tokens exact=true captures={d} hits={d}\n", .{
                tc.label, tc.b, steps, d_caps, d_hits,
            });
        }
    }

    // 2. Inkling2 Radix + KV Offload + Graph parity
    {
        var prompt_a: [272]u32 = undefined;
        var prompt_b: [272]u32 = undefined;
        for (0..272) |i| {
            const base: u32 = @intCast((i * 19 + 41) % (decode.VOCAB_SIZE - 16) + 8);
            prompt_a[i] = base;
            prompt_b[i] = if (i < 256) base else @intCast((i * 37 + 211) % (decode.VOCAB_SIZE - 16) + 8);
        }
        const batch_prompts = [_][]const u32{ &prompt_b, &prompt_b, &prompt_b, &prompt_b };

        const eager_outs = blk: {
            var eng = try continuous_batch.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
                .kv_mode = .int8_per32,
                .dense_mode = .w8a16,
                .speculator_mode = .none,
                .enable_megakernel = false,
                .enable_graphs = false,
                .max_active_seqs = 4,
                .prefill_chunk = 256,
                .blocks_per_visit = 128,
                .max_seq_len = 512,
                .kv_offload_ram_mb = 64,
            }, p3_k, bk, vk);
            defer eng.deinit();

            const wa = try collectInkling2Batch(allocator, &eng, &.{&prompt_a}, 2);
            freeTokMatrix(allocator, wa);
            break :blk try collectInkling2Batch(allocator, &eng, &batch_prompts, 8);
        };
        defer freeTokMatrix(allocator, eager_outs);

        var eng_g = try continuous_batch.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .w8a16,
            .speculator_mode = .none,
            .enable_megakernel = false,
            .enable_graphs = true,
            .max_active_seqs = 4,
            .prefill_chunk = 256,
            .blocks_per_visit = 128,
            .max_seq_len = 512,
            .kv_offload_ram_mb = 64,
        }, p3_k, bk, vk);
        defer eng_g.deinit();

        const wag = try collectInkling2Batch(allocator, &eng_g, &.{&prompt_a}, 2);
        freeTokMatrix(allocator, wag);
        const hits_before = eng_g.total_radix_hits;
        const graph_outs = try collectInkling2Batch(allocator, &eng_g, &batch_prompts, 8);
        defer freeTokMatrix(allocator, graph_outs);

        for (0..4) |bi| {
            if (!std.mem.eql(u32, eager_outs[bi], graph_outs[bi])) {
                try out.print("[FAIL] graphs_inkling2_radix_offload stream={d}: eager={any} graph={any}\n", .{
                    bi, eager_outs[bi], graph_outs[bi],
                });
                return error.VerificationFailed;
            }
        }
        const radix_hits = eng_g.total_radix_hits - hits_before;
        if (radix_hits < 4 or eng_g.b_ws.graph_hits == 0) {
            try out.print("[FAIL] graphs_inkling2_radix_offload: radix_hits={d} graph_hits={d}\n", .{ radix_hits, eng_g.b_ws.graph_hits });
            return error.VerificationFailed;
        }
        try out.print("[PASS] graphs_inkling2_radix_offload (B=4 + 64MB RAM offload): exact=32/32 radix_hits={d} graph_captures={d} graph_hits={d}\n", .{
            radix_hits, eng_g.b_ws.graph_captures, eng_g.b_ws.graph_hits,
        });
    }

    // 3. Inkling2 TP=2 eager vs graph parity (when >= 2 GPUs passed via --gpus)
    if (gpu_ids.len >= 2 and topo.num_gpus >= 2) {
        const w: usize = 2;
        var tp_grp = try p2p_tp.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_ids[0..w], 4 * 1024 * 1024);
        defer tp_grp.deinit();

        var kernels_p: [2]prefill.Phase3Kernels = undefined;
        var kernels_b: [2]batched_decode.BatchedDecodeKernels = undefined;
        var queues: [2]hal.QueueHandle = undefined;
        var sigs: [2]hal.Signal = undefined;
        var models: [2]decode.MegaModel = undefined;
        var workspaces: [2]batched_decode.BatchedDecodeWorkspace = undefined;
        var m_ptrs: [2]*decode.MegaModel = undefined;
        var ws_ptrs: [2]*batched_decode.BatchedDecodeWorkspace = undefined;

        var q_n: usize = 0;
        var s_n: usize = 0;
        var m_n: usize = 0;
        var ws_n: usize = 0;
        defer {
            for (0..ws_n) |r| workspaces[r].deinit(device);
            for (0..m_n) |r| models[r].deinit();
            for (0..s_n) |r| device.freeSignal(@intCast(r), sigs[r]);
            for (0..q_n) |r| device.destroyQueue(queues[r]);
        }

        for (0..w) |r| {
            kernels_p[r] = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), false);
            kernels_b[r] = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), kernels_p[r]);
            queues[r] = try device.createQueue(@intCast(r), .high);
            q_n = r + 1;
            sigs[r] = try device.allocSignal(@intCast(r));
            s_n = r + 1;
            models[r] = try decode.MegaModel.initShardedEx(allocator, device, @intCast(r), mem_kind, .int8_per32, 2, 128, 512, @intCast(w), @intCast(r), tp_grp.state_vas[r], false);
            m_n = r + 1;
            workspaces[r] = try batched_decode.BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &models[r], 2);
            ws_n = r + 1;
            m_ptrs[r] = &models[r];
            ws_ptrs[r] = &workspaces[r];
        }

        const steps: usize = 12;
        const pos0 = [2]u32{ 250, 252 };
        const sids = [2]u32{ 0, 1 };
        var ref_tp: [steps][2]u32 = undefined;

        for (0..w) |r| {
            try seedMultiSeqForGraph(&models[r], .int8_per32, &pos0);
            workspaces[r].enable_graphs = false;
        }
        {
            var cur_t = [2]u32{ 42, 59 };
            var cur_p = pos0;
            var out_t: [2]u32 = undefined;
            for (0..steps) |st| {
                try batched_decode.runBatchedDecodeStepTp(m_ptrs[0..w], ws_ptrs[0..w], queues[0..w], sigs[0..w], kernels_b[0..w], &tp_grp, .int8_per32, abi.HIX2_DENSE_MODE_W8A16, &cur_t, &cur_p, &sids, 0, null, &out_t, null);
                ref_tp[st] = out_t;
                cur_t = out_t;
                cur_p[0] += 1;
                cur_p[1] += 1;
            }
        }

        for (0..w) |r| {
            try seedMultiSeqForGraph(&models[r], .int8_per32, &pos0);
            workspaces[r].enable_graphs = true;
        }
        {
            var cur_t = [2]u32{ 42, 59 };
            var cur_p = pos0;
            var out_t: [2]u32 = undefined;
            for (0..steps) |st| {
                try batched_decode.runBatchedDecodeStepTp(m_ptrs[0..w], ws_ptrs[0..w], queues[0..w], sigs[0..w], kernels_b[0..w], &tp_grp, .int8_per32, abi.HIX2_DENSE_MODE_W8A16, &cur_t, &cur_p, &sids, 0, null, &out_t, null);
                for (0..2) |bi| {
                    if (out_t[bi] != ref_tp[st][bi]) {
                        try out.print("[FAIL] graphs_inkling2_tp2 st={d} bi={d}: eager={d} graph={d}\n", .{ st, bi, ref_tp[st][bi], out_t[bi] });
                        return error.VerificationFailed;
                    }
                }
                cur_t = out_t;
                cur_p[0] += 1;
                cur_p[1] += 1;
            }
        }
        try tp_grp.checkAbort();
        if (workspaces[0].graph_hits == 0 or workspaces[1].graph_hits == 0) {
            return error.VerificationFailed;
        }
        try out.print("[PASS] graphs_inkling2_tp2 (B=2, 12 steps): exact=24/24 r0_hits={d} r1_hits={d}\n", .{
            workspaces[0].graph_hits, workspaces[1].graph_hits,
        });
    }

    // 4. Qwen4 eager vs graph + Radix parity (split-KV boundary, sparse indexer boundary, stochastic sampling)
    {
        const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_graphs");
        defer cleanupTmpDir(allocator, tmp_dir);
        const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
        defer allocator.free(pack_path);

        try qwen4_pack_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
        _ = try qwen4_pack.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

        var eng = try qwen4_runner.Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 2560,
            .max_chunk = 128,
            .max_active_seqs = 4,
            .served_model_name = "qwen4-graphs-test",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 512,
        });
        defer eng.deinit();

        // 4a. B=1 crossing split-KV threshold (124 -> 140)
        var p_split: [124]u32 = undefined;
        for (0..124) |i| p_split[i] = @intCast(1 + (i * 17 + 9) % 120);
        eng.cfg.enable_graphs = false;
        eng.clearRadixCache();
        const r_b1_e = try runQwen4Single(allocator, eng, &p_split, .{ .max_tokens = 16, .temperature = 0.0 });
        defer allocator.free(r_b1_e);

        eng.cfg.enable_graphs = true;
        eng.clearRadixCache();
        const r_b1_g = try runQwen4Single(allocator, eng, &p_split, .{ .max_tokens = 16, .temperature = 0.0 });
        defer allocator.free(r_b1_g);
        if (!std.mem.eql(u32, r_b1_e, r_b1_g)) {
            try out.print("[FAIL] graphs_qwen4_b1_split: eager={any} graph={any}\n", .{ r_b1_e, r_b1_g });
            return error.VerificationFailed;
        }

        // 4b. B=1 crossing QSA sparse indexer_budget (2040 -> 2056)
        var p_sparse: [2040]u32 = undefined;
        for (0..2040) |i| p_sparse[i] = @intCast(1 + (i * 23 + 31) % 120);
        eng.cfg.enable_graphs = false;
        eng.clearRadixCache();
        const r_sp_e = try runQwen4Single(allocator, eng, &p_sparse, .{ .max_tokens = 16, .temperature = 0.0 });
        defer allocator.free(r_sp_e);

        eng.cfg.enable_graphs = true;
        eng.clearRadixCache();
        const r_sp_g = try runQwen4Single(allocator, eng, &p_sparse, .{ .max_tokens = 16, .temperature = 0.0 });
        defer allocator.free(r_sp_g);
        if (!std.mem.eql(u32, r_sp_e, r_sp_g)) {
            try out.print("[FAIL] graphs_qwen4_b1_sparse: eager={any} graph={any}\n", .{ r_sp_e, r_sp_g });
            return error.VerificationFailed;
        }

        // 4c. B=4 stochastic + Radix prefix warm hit + graph parity
        var qa: [208]u32 = undefined;
        var qb: [4][208]u32 = undefined;
        var qb_slices: [4][]const u32 = undefined;
        var samps_stoch: [4]util.sampling.SamplingParams = undefined;
        for (0..208) |i| {
            const base: u32 = @intCast(1 + (i * 13 + 7) % 120);
            qa[i] = base;
            for (0..4) |bi| {
                qb[bi][i] = if (i < 192) base else @intCast(1 + (i * (29 + bi * 4) + 11) % 120);
            }
        }
        for (0..4) |bi| {
            qb_slices[bi] = &qb[bi];
            samps_stoch[bi] = .{ .max_tokens = 10, .temperature = 0.8, .top_k = 40, .top_p = 0.95, .seed = 777 + @as(u64, bi) };
        }

        eng.cfg.enable_graphs = false;
        eng.clearRadixCache();
        const qw_e = try runQwen4Single(allocator, eng, &qa, .{ .max_tokens = 2, .temperature = 0.0 });
        allocator.free(qw_e);
        const qb_e = try runQwen4Batch(allocator, eng, &qb_slices, &samps_stoch);
        defer freeTokMatrix(allocator, qb_e);

        eng.cfg.enable_graphs = true;
        eng.clearRadixCache();
        const r_hits0 = eng.total_radix_hits;
        const qw_g = try runQwen4Single(allocator, eng, &qa, .{ .max_tokens = 2, .temperature = 0.0 });
        allocator.free(qw_g);
        const qb_g = try runQwen4Batch(allocator, eng, &qb_slices, &samps_stoch);
        defer freeTokMatrix(allocator, qb_g);

        for (0..4) |bi| {
            if (!std.mem.eql(u32, qb_e[bi], qb_g[bi])) {
                try out.print("[FAIL] graphs_qwen4_b4_stochastic bi={d}: eager={any} graph={any}\n", .{ bi, qb_e[bi], qb_g[bi] });
                return error.VerificationFailed;
            }
        }
        const q_rhits = eng.total_radix_hits - r_hits0;
        if (eng.graph_captures == 0 or eng.graph_hits == 0 or q_rhits < 4) {
            try out.print("[FAIL] graphs_qwen4 metrics: captures={d} hits={d} radix_hits={d}\n", .{
                eng.graph_captures, eng.graph_hits, q_rhits,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] graphs_qwen4 (split_kv + sparse_qsa + B=4 stochastic + Radix): exact=true captures={d} hits={d} radix_hits={d}\n", .{
            eng.graph_captures, eng.graph_hits, q_rhits,
        });
    }

    try out.flush();
}

pub fn runBench16k1kSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    out: anytype,
) !void {
    const prompt_len: usize = 16384;
    const prefix_len: usize = 15872;
    const gen_1k: u32 = 1024;

    // -----------------------------------------------------------------------
    // 1. Inkling-2-Mini 16K input + 1K output (Cold B=1 Megakernel + Radix Warm + B=4 Eager vs Graph)
    // -----------------------------------------------------------------------
    {
        const p_cold = try allocator.alloc(u32, prompt_len);
        defer allocator.free(p_cold);
        const p_warm = try allocator.alloc(u32, prompt_len);
        defer allocator.free(p_warm);
        for (0..prompt_len) |i| {
            const base: u32 = @intCast((i * 17 + 42) % (decode.VOCAB_SIZE - 16) + 8);
            p_cold[i] = base;
            p_warm[i] = if (i < prefix_len) base else @intCast((i * 37 + 211) % (decode.VOCAB_SIZE - 16) + 8);
        }

        var eng = try continuous_batch.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .w8a16,
            .speculator_mode = .none,
            .enable_megakernel = true,
            .enable_graphs = true,
            .max_active_seqs = 4,
            .prefill_chunk = 512,
            .blocks_per_visit = 2560,
            .max_seq_len = 18432,
        }, p3_k, bk, vk);
        defer eng.deinit();

        // 1a. Parity reference for first 8 tokens on p_warm cold
        const warm_ref8 = try collectInkling2Batch(allocator, &eng, &.{p_warm}, 8);
        defer freeTokMatrix(allocator, warm_ref8);
        eng.clearRadixCache();

        // 1b. Cold 16,384 input + 1,024 output (B=1 megakernel)
        var cold_out = std.ArrayList(u32).empty;
        defer cold_out.deinit(allocator);
        const id_c = try eng.enqueue(p_cold, &.{}, .{ .max_tokens = gen_1k, .temperature = 0.0 }, null);
        const tc_0 = nowNs();
        var tc_first: i128 = tc_0;
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_c) {
                    if (cold_out.items.len == 0) tc_first = nowNs();
                    try cold_out.append(allocator, d.token_id);
                }
            }
        }
        const tc_1 = nowNs();
        if (cold_out.items.len != gen_1k) return error.VerificationFailed;
        const cold_ttft_ms = @as(f64, @floatFromInt(tc_first - tc_0)) / 1.0e6;
        const cold_dec_ms = @as(f64, @floatFromInt(tc_1 - tc_first)) / 1.0e6;
        const cold_e2e_ms = @as(f64, @floatFromInt(tc_1 - tc_0)) / 1.0e6;
        const cold_itl_ms = cold_dec_ms / @as(f64, @floatFromInt(gen_1k - 1));
        try out.print(
            "[BENCH 16K+1K] Inkling2 COLD B=1 (w8a16_i8kv megakernel): ttft={d:.2} ms ({d:.1} pref tok/s) decode_itl={d:.2} ms ({d:.1} tok/s) total={d:.2} ms\n",
            .{
                cold_ttft_ms,
                @as(f64, @floatFromInt(prompt_len)) * 1000.0 / cold_ttft_ms,
                cold_itl_ms,
                1000.0 / cold_itl_ms,
                cold_e2e_ms,
            },
        );

        // 1c. Warm Radix Prefix-Cached 15,872 + 512 suffix + 1,024 output (B=1 megakernel)
        var warm_out = std.ArrayList(u32).empty;
        defer warm_out.deinit(allocator);
        const saved_0 = eng.total_prefill_tokens_saved;
        const id_w = try eng.enqueue(p_warm, &.{}, .{ .max_tokens = gen_1k, .temperature = 0.0 }, null);
        const tw_0 = nowNs();
        var tw_first: i128 = tw_0;
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_w) {
                    if (warm_out.items.len == 0) tw_first = nowNs();
                    try warm_out.append(allocator, d.token_id);
                }
            }
        }
        const tw_1 = nowNs();
        const saved_d = eng.total_prefill_tokens_saved - saved_0;
        if (warm_out.items.len != gen_1k or saved_d < prefix_len or !std.mem.eql(u32, warm_out.items[0..8], warm_ref8[0])) {
            const got_slice = if (warm_out.items.len >= 8) warm_out.items[0..8] else warm_out.items;
            try out.print("[FAIL] bench16k1k Inkling2 warm radix parity: len={d} saved={d} ref={any} got={any}\n", .{ warm_out.items.len, saved_d, warm_ref8[0], got_slice });
            return error.VerificationFailed;
        }
        const warm_ttft_ms = @as(f64, @floatFromInt(tw_first - tw_0)) / 1.0e6;
        const warm_dec_ms = @as(f64, @floatFromInt(tw_1 - tw_first)) / 1.0e6;
        const warm_itl_ms = warm_dec_ms / @as(f64, @floatFromInt(gen_1k - 1));
        try out.print(
            "[BENCH 16K+1K] Inkling2 RADIX WARM B=1 (hit={d} new=512 gen=1024): ttft={d:.2} ms ({d:.2}x speedup) decode_itl={d:.2} ms ({d:.1} tok/s) parity_8=exact\n",
            .{ saved_d, warm_ttft_ms, cold_ttft_ms / warm_ttft_ms, warm_itl_ms, 1000.0 / warm_itl_ms },
        );

        // 1d. B=4 at 16K context (shared 15,872 prefix + 4x 512 suffixes, 64 decode steps): Eager vs Graph
        var batch_prompts_storage: [4][]u32 = undefined;
        var batch_prompts: [4][]const u32 = undefined;
        for (0..4) |bi| {
            batch_prompts_storage[bi] = try allocator.alloc(u32, prompt_len);
            for (0..prompt_len) |i| {
                batch_prompts_storage[bi][i] = if (i < prefix_len)
                    p_cold[i]
                else
                    @intCast((i * (37 + bi * 6) + 211 + bi * 13) % (decode.VOCAB_SIZE - 16) + 8);
            }
            batch_prompts[bi] = batch_prompts_storage[bi];
        }
        defer for (0..4) |bi| allocator.free(batch_prompts_storage[bi]);

        const dec_steps_b4: u32 = 64;
        var eager_toks: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (&eager_toks) |*et| et.deinit(allocator);
        var graph_toks: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (&graph_toks) |*gt| gt.deinit(allocator);

        var eager_dec_ms: f64 = 0;
        var graph_dec_ms: f64 = 0;
        for ([_]bool{ false, true }) |use_g| {
            eng.clearRadixCache();
            eng.b_ws.enable_graphs = use_g;
            const w_init = try collectInkling2Batch(allocator, &eng, &.{p_cold[0..prefix_len]}, 1);
            freeTokMatrix(allocator, w_init);

            var ids: [4]u64 = undefined;
            for (0..4) |bi| {
                ids[bi] = try eng.enqueue(batch_prompts[bi], &.{}, .{ .max_tokens = dec_steps_b4, .temperature = 0.0 }, null);
            }
            const dst = if (use_g) &graph_toks else &eager_toks;
            var t_dec0: i128 = 0;
            var got_first = false;
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    for (0..4) |bi| {
                        if (d.req_id == ids[bi]) try dst[bi].append(allocator, d.token_id);
                    }
                }
                if (!got_first and dst[0].items.len >= 2 and dst[1].items.len >= 2 and dst[2].items.len >= 2 and dst[3].items.len >= 2) {
                    t_dec0 = nowNs();
                    got_first = true;
                }
            }
            const t_dec1 = nowNs();
            const dt_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1.0e6;
            if (use_g) graph_dec_ms = dt_ms else eager_dec_ms = dt_ms;
        }
        for (0..4) |bi| {
            if (!std.mem.eql(u32, eager_toks[bi].items, graph_toks[bi].items)) {
                try out.print("[FAIL] bench16k1k Inkling2 B=4 graph parity bi={d}\n", .{bi});
                return error.VerificationFailed;
            }
        }
        const n_timed_toks: f64 = @floatFromInt((dec_steps_b4 - 2) * 4);
        const e_tps = n_timed_toks * 1000.0 / eager_dec_ms;
        const g_tps = n_timed_toks * 1000.0 / graph_dec_ms;
        try out.print(
            "[BENCH 16K+1K] Inkling2 B=4@16K: eager={d:.2} ms ({d:.1} tok/s) graph={d:.2} ms ({d:.1} tok/s) speedup={d:.2}x graph_hits={d} parity=exact\n",
            .{ eager_dec_ms, e_tps, graph_dec_ms, g_tps, eager_dec_ms / graph_dec_ms, eng.b_ws.graph_hits },
        );
    }

    // -----------------------------------------------------------------------
    // 2. Qwen4 16K context: Cold vs Radix Warm TTFT + B=4 Eager vs Graph Decode
    // -----------------------------------------------------------------------
    {
        const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_16k");
        defer cleanupTmpDir(allocator, tmp_dir);
        const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
        defer allocator.free(pack_path);

        try qwen4_pack_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
        _ = try qwen4_pack.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

        var eng = try qwen4_runner.Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 18432,
            .max_chunk = 512,
            .max_active_seqs = 4,
            .served_model_name = "qwen4-bench-16k",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 2560,
        });
        defer eng.deinit();

        const q_cold = try allocator.alloc(u32, prompt_len);
        defer allocator.free(q_cold);
        const q_warm = try allocator.alloc(u32, prompt_len);
        defer allocator.free(q_warm);
        for (0..prompt_len) |i| {
            const base: u32 = @intCast(1 + (i * 19 + 7) % 120);
            q_cold[i] = base;
            q_warm[i] = if (i < prefix_len) base else @intCast(1 + (i * 31 + 11) % 120);
        }

        // Cold 16K prefill + 16 decode tokens
        const id_qc = try eng.enqueue(q_cold, &.{}, .{ .max_tokens = 16, .temperature = 0.0 }, null);
        const tqc_0 = nowNs();
        var tqc_first: i128 = tqc_0;
        var qc_toks = std.ArrayList(u32).empty;
        defer qc_toks.deinit(allocator);
        var q_done = false;
        while (!q_done) {
            _ = try eng.step();
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_qc) {
                    if (qc_toks.items.len == 0) tqc_first = nowNs();
                    if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > qc_toks.items.len) {
                        try qc_toks.append(allocator, d.token_id);
                    }
                    if (d.finished) q_done = true;
                }
            }
        }
        const qcold_ttft_ms = @as(f64, @floatFromInt(tqc_first - tqc_0)) / 1.0e6;

        // Warm Radix 15,872 hit + 512 suffix + 16 decode
        const qsaved_0 = eng.total_prefill_tokens_saved;
        const id_qw = try eng.enqueue(q_warm, &.{}, .{ .max_tokens = 16, .temperature = 0.0 }, null);
        const tqw_0 = nowNs();
        var tqw_first: i128 = tqw_0;
        var qw_cnt: usize = 0;
        var qw_done = false;
        while (!qw_done) {
            _ = try eng.step();
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_qw) {
                    if (qw_cnt == 0) tqw_first = nowNs();
                    if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > qw_cnt) {
                        qw_cnt += 1;
                    }
                    if (d.finished) qw_done = true;
                }
            }
        }
        const qwarm_ttft_ms = @as(f64, @floatFromInt(tqw_first - tqw_0)) / 1.0e6;
        const qsaved = eng.total_prefill_tokens_saved - qsaved_0;
        if (qsaved < prefix_len) {
            try out.print("[FAIL] bench16k1k Qwen4 warm radix: qsaved={d} expected>={d}\n", .{ qsaved, prefix_len });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print(
            "[BENCH 16K+1K] Qwen4 TTFT (sparse QSA @ 16K): cold={d:.2} ms warm_radix={d:.2} ms ({d:.2}x speedup, saved={d} tok)\n",
            .{ qcold_ttft_ms, qwarm_ttft_ms, qcold_ttft_ms / qwarm_ttft_ms, qsaved },
        );
        try out.flush();

        // B=4 at 16K context (shared 15,872 + 4x 128 suffix, 32 decode steps): Eager vs Graph
        const q_b_len: usize = prefix_len + 128;
        var qbp_storage: [4][]u32 = undefined;
        var qbp: [4][]const u32 = undefined;
        for (0..4) |bi| {
            qbp_storage[bi] = try allocator.alloc(u32, q_b_len);
            for (0..q_b_len) |i| {
                qbp_storage[bi][i] = if (i < prefix_len)
                    q_cold[i]
                else
                    @intCast(1 + (i * (37 + bi * 5) + 17 + bi) % 120);
            }
            qbp[bi] = qbp_storage[bi];
        }
        defer for (0..4) |bi| allocator.free(qbp_storage[bi]);

        const q_dec_steps: u32 = 32;
        var qe_toks: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (&qe_toks) |*et| et.deinit(allocator);
        var qg_toks: [4]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (&qg_toks) |*gt| gt.deinit(allocator);
        var qe_ms: f64 = 0;
        var qg_ms: f64 = 0;

        for ([_]bool{ false, true }) |use_g| {
            eng.clearRadixCache();
            eng.cfg.enable_graphs = use_g;
            const wp = try runQwen4Single(allocator, eng, q_cold[0..prefix_len], .{ .max_tokens = 1, .temperature = 0.0 });
            allocator.free(wp);

            var ids: [4]u64 = undefined;
            var done = [4]bool{ false, false, false, false };
            for (0..4) |bi| {
                ids[bi] = try eng.enqueue(qbp[bi], &.{}, .{ .max_tokens = q_dec_steps, .temperature = 0.0 }, null);
            }
            const dst = if (use_g) &qg_toks else &qe_toks;
            var t_dec0: i128 = 0;
            var got_first = false;
            while (!(done[0] and done[1] and done[2] and done[3])) {
                _ = try eng.step();
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    for (0..4) |bi| {
                        if (d.req_id == ids[bi]) {
                            if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > dst[bi].items.len) {
                                try dst[bi].append(allocator, d.token_id);
                            }
                            if (d.finished) done[bi] = true;
                        }
                    }
                }
                if (!got_first and dst[0].items.len >= 2 and dst[1].items.len >= 2 and dst[2].items.len >= 2 and dst[3].items.len >= 2) {
                    t_dec0 = nowNs();
                    got_first = true;
                }
            }
            const t_dec1 = nowNs();
            const dt_ms = @as(f64, @floatFromInt(t_dec1 - t_dec0)) / 1.0e6;
            if (use_g) qg_ms = dt_ms else qe_ms = dt_ms;
        }
        for (0..4) |bi| {
            if (!std.mem.eql(u32, qe_toks[bi].items, qg_toks[bi].items)) {
                try out.print("[FAIL] bench16k1k Qwen4 B=4 graph parity bi={d} eager={any} graph={any}\n", .{ bi, qe_toks[bi].items, qg_toks[bi].items });
                try out.flush();
                return error.VerificationFailed;
            }
        }
        const n_qt: f64 = @floatFromInt((q_dec_steps - 2) * 4);
        if (eng.graph_hits == 0) {
            try out.print("[FAIL] bench16k1k Qwen4 graph_hits=0\n", .{});
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print(
            "[BENCH 16K+1K] Qwen4 B=4@16K: eager={d:.2} ms ({d:.1} tok/s) graph={d:.2} ms ({d:.1} tok/s) speedup={d:.2}x graph_hits={d} parity=exact\n",
            .{ qe_ms, n_qt * 1000.0 / qe_ms, qg_ms, n_qt * 1000.0 / qg_ms, qe_ms / qg_ms, eng.graph_hits },
        );
    }

    try out.flush();
}
