const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util_mod = @import("util");
const hal = @import("hal/hal.zig");
const kfd_aql = @import("hal/kfd_aql.zig");
const hip_thin = @import("hal/hip_thin.zig");
const elf_hsaco = @import("hal/elf_hsaco.zig");
const safetensors = @import("loader/safetensors.zig");
const hi2 = @import("loader/hi2_repack.zig");
const hix2pack = @import("loader/hix2pack.zig");
const pack_inkling2 = @import("loader/pack_inkling2.zig");
const hf_hub = @import("loader/hf_hub.zig");
const model_config = @import("loader/model_config.zig");
const model_resolver = @import("loader/model_resolver.zig");
const tokenizer = @import("loader/tokenizer.zig");
const arena = @import("mem/arena.zig");
const hazards = @import("mem/hazards.zig");
const kv_conv_pager = @import("mem/kv_conv_pager.zig");
const radix_tree = @import("mem/radix_tree.zig");
const layer0 = @import("model/inkling2_layer0.zig");
const hi2_v5_test = @import("model/hi2_v5_test.zig");
const qwen4_test = @import("model/qwen4/test_ops.zig");
const qwen4_runner = @import("model/qwen4/runner.zig");
const cfg = @import("model/inkling2_config.zig").Inkling2Config;
const decode = @import("model/inkling2_decode.zig");
const prefill = @import("model/inkling2_prefill.zig");
const batched_decode = @import("model/inkling2_batched_decode.zig");
const dspark = @import("model/inkling2_dspark.zig");
const multimodal_decode = @import("server/multimodal_decode.zig");
const openai_anthropic = @import("server/openai_anthropic.zig");
const io_uring_http = @import("server/io_uring_http.zig");
const continuous_batch = @import("sched/continuous_batch.zig");
const p2p_tp = @import("sched/p2p_tp.zig");
const ebpf_monitor = @import("sched/ebpf_monitor.zig");
const vcn = @import("hal/vcn.zig");
const vision = @import("model/vision_host.zig");

comptime {
    if (@sizeOf(abi.Hix2PingArgs) != 16) @compileError("Hix2PingArgs size mismatch");
    if (@sizeOf(abi.Hix2Fwht128Args) != 32) @compileError("Hix2Fwht128Args size mismatch");
    if (@sizeOf(abi.Hix2FwhtScaleArgs) != 48) @compileError("Hix2FwhtScaleArgs size mismatch");
    if (@sizeOf(abi.Hix2GemvArgs) != 112) @compileError("Hix2GemvArgs size mismatch");
}

fn pwSign(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% abi.HIX2_HASH_MUL;
    return if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
}

fn fwht128CpuF64(x_f16: []const u16, y_f16: []u16, num_tiles: u32, col_off: u32, seed: u32) void {
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    var buf: [128]f64 = undefined;

    for (0..num_tiles) |t| {
        const base: usize = t * 128;
        for (0..128) |j| {
            const h: f16 = @bitCast(x_f16[base + j]);
            const v: f64 = @floatCast(h);
            buf[j] = v * pwSign(seed, col_off + @as(u32, @intCast(base + j)));
        }
        var step: usize = 1;
        while (step < 128) : (step <<= 1) {
            var i: usize = 0;
            while (i < 128) : (i += step * 2) {
                for (0..step) |k| {
                    const a = buf[i + k];
                    const b = buf[i + k + step];
                    buf[i + k] = a + b;
                    buf[i + k + step] = a - b;
                }
            }
        }
        for (0..128) |j| {
            const out_h: f16 = @floatCast(buf[j] * inv_sqrt128);
            y_f16[base + j] = @bitCast(out_h);
        }
    }
}

const nowNs = util_mod.common.nowNs;

fn checkNoRocmLoaded(io: std.Io, allocator: std.mem.Allocator) !bool {
    const maps = std.Io.Dir.cwd().readFileAlloc(io, "/proc/self/maps", allocator, .limited(4 * 1024 * 1024)) catch return true;
    defer allocator.free(maps);
    const forbidden = [_][]const u8{ "libamdhip64", "libhsa-runtime64", "librocblas", "libhipblas", "librccl" };
    for (forbidden) |needle| {
        if (std.mem.indexOf(u8, maps, needle) != null) return false;
    }
    return true;
}

fn readEvictedMs(io: std.Io, allocator: std.mem.Allocator) u64 {
    const pid = linux.getpid();
    var path_buf: [128]u8 = undefined;
    const proc_dir_path = std.fmt.bufPrint(&path_buf, "/sys/class/kfd/kfd/proc/{d}", .{pid}) catch return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, proc_dir_path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);

    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.startsWith(u8, entry.name, "stats_")) {
            var ev_path_buf: [256]u8 = undefined;
            const ev_path = std.fmt.bufPrint(&ev_path_buf, "{s}/{s}/evicted_ms", .{ proc_dir_path, entry.name }) catch continue;
            const data = std.Io.Dir.cwd().readFileAlloc(io, ev_path, allocator, .limited(256)) catch continue;
            defer allocator.free(data);
            const trimmed = std.mem.trim(u8, data, " \t\r\n");
            total += std.fmt.parseInt(u64, trimmed, 10) catch 0;
        }
    }
    return total;
}

fn readDrmVramUsedBytes(io: std.Io, allocator: std.mem.Allocator, drm_render_minor: u32) ?u64 {
    var path_buf: [128]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "/sys/class/drm/renderD{d}/device/mem_info_vram_used", .{drm_render_minor}) catch return null;
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64)) catch return null;
    defer allocator.free(data);
    const trimmed = std.mem.trim(u8, data, " \t\r\n");
    return std.fmt.parseInt(u64, trimmed, 10) catch null;
}

fn waitForVramDrain(
    io: std.Io,
    allocator: std.mem.Allocator,
    drm_render_minor: u32,
    vram_total: u64,
    needed_bytes: u64,
    reserve_bytes: u64,
) ?u64 {
    var used = readDrmVramUsedBytes(io, allocator, drm_render_minor) orelse return null;
    var attempts: usize = 0;
    while ((vram_total -| used) < (needed_bytes +| reserve_bytes) and attempts < 40) : (attempts += 1) {
        var ts = linux.timespec{ .sec = 0, .nsec = 50 * 1000 * 1000 };
        _ = linux.nanosleep(&ts, null);
        used = readDrmVramUsedBytes(io, allocator, drm_render_minor) orelse return used;
    }
    return used;
}

const SynthRaw = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    code_off: []u32,
    row_scale: []u16,
    row_nbits: []u8,
    col_scale: ?[]u16,
    cb2: [4]u16,
    cb3: [8]u16,
    cb4: [16]u16,
    r_total: u32,
    k_pad: u32,

    fn asRaw(self: *const SynthRaw) hi2.RawHi2Tensor {
        return .{
            .r_total = self.r_total,
            .k_pad = self.k_pad,
            .codes = self.codes,
            .code_off = self.code_off,
            .row_scale = self.row_scale,
            .row_nbits = self.row_nbits,
            .col_scale = self.col_scale,
            .cb2 = self.cb2,
            .cb3 = self.cb3,
            .cb4 = self.cb4,
        };
    }

    fn deinit(self: *SynthRaw) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.code_off);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.row_nbits);
        if (self.col_scale) |cs| self.allocator.free(cs);
    }
};

fn buildSynthHi2Tensor(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_pad: u32,
    with_col_scale: bool,
    seed_mix: u32,
) !SynthRaw {
    const code_off = try allocator.alloc(u32, r_total + 1);
    errdefer allocator.free(code_off);
    const row_scale = try allocator.alloc(u16, r_total);
    errdefer allocator.free(row_scale);
    const row_nbits = try allocator.alloc(u8, r_total);
    errdefer allocator.free(row_nbits);

    var codes_list = std.ArrayList(u32).empty;
    errdefer codes_list.deinit(allocator);

    const row_codes = try allocator.alloc(u8, k_pad);
    defer allocator.free(row_codes);

    var cur_off: u32 = 0;
    for (0..r_total) |r| {
        code_off[r] = cur_off;
        // Mixed-width distribution (~57% INT3, ~29% INT4, ~14% INT2)
        const bucket = (r + seed_mix) % 7;
        const nb: u8 = if (bucket < 4) 3 else if (bucket < 6) 4 else 2;
        row_nbits[r] = nb;

        const sign_mult: f64 = if ((r % 5) == 0) -1.0 else 1.0;
        const rs_f: f64 = (0.015 + 0.004 * @as(f64, @floatFromInt(r % 7))) * sign_mult;
        row_scale[r] = @bitCast(@as(f16, @floatCast(rs_f)));

        const mod: u32 = @as(u32, 1) << @intCast(nb);
        for (0..k_pad) |c| {
            const mix = ((@as(u32, @intCast(r)) *% 2654435761 +% @as(u32, @intCast(c)) *% 2246822519 +% seed_mix) >> 24);
            row_codes[c] = @intCast(mix % mod);
        }

        const nw = try hi2.rowWordsV4(k_pad, nb);
        const ws = try allocator.alloc(u32, nw);
        defer allocator.free(ws);
        try hi2.packCodesV4(row_codes, nb, ws);
        try codes_list.appendSlice(allocator, ws);
        cur_off += nw;
    }
    code_off[r_total] = cur_off;

    var col_scale: ?[]u16 = null;
    if (with_col_scale) {
        const cs = try allocator.alloc(u16, k_pad);
        for (cs, 0..) |*dst, c| {
            const v: f64 = 0.85 + 0.05 * @as(f64, @floatFromInt((c + seed_mix) % 8));
            dst.* = @bitCast(@as(f16, @floatCast(v)));
        }
        col_scale = cs;
    }

    // Asymmetric QAD-perturbed codebooks around Gauss-LM defaults
    var cb2: [4]u16 = undefined;
    for (hi2.GAUSS_LM_2, 0..) |bits, i| {
        const base: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const delta: f64 = 0.03 * @as(f64, @floatFromInt(@as(isize, @intCast(i)) - 1));
        cb2[i] = @bitCast(@as(f16, @floatCast(base + delta)));
    }
    var cb3: [8]u16 = undefined;
    for (hi2.GAUSS_LM_3, 0..) |bits, i| {
        const base: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const delta: f64 = 0.015 * @as(f64, @floatFromInt(@as(isize, @intCast(i % 5)) - 2));
        cb3[i] = @bitCast(@as(f16, @floatCast(base + delta)));
    }
    var cb4: [16]u16 = undefined;
    for (hi2.GAUSS_LM_4, 0..) |bits, i| {
        const base: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const delta: f64 = 0.01 * @as(f64, @floatFromInt(@as(isize, @intCast(i % 7)) - 3));
        cb4[i] = @bitCast(@as(f16, @floatCast(base + delta)));
    }

    return .{
        .allocator = allocator,
        .codes = try codes_list.toOwnedSlice(allocator),
        .code_off = code_off,
        .row_scale = row_scale,
        .row_nbits = row_nbits,
        .col_scale = col_scale,
        .cb2 = cb2,
        .cb3 = cb3,
        .cb4 = cb4,
        .r_total = r_total,
        .k_pad = k_pad,
    };
}

fn uploadSlice(device: hal.DeviceHAL, kind: hal.MemKind, bytes: []const u8) !hal.GpuBuf {
    const alloc_bytes = @max(bytes.len, 4096);
    const buf = try device.allocMem(0, alloc_bytes, kind);
    errdefer device.freeMem(buf);
    if (bytes.len > 0) try device.copyH2D(buf, 0, bytes);
    return buf;
}

const FwhtScaleKernelArgs = abi.Hix2FwhtScaleArgs;
const Hi2GemvKernelArgs = abi.Hix2GemvArgs;

fn runHi2GemvCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fwht_scale_k: hal.KernelDesc,
    gemv_k: hal.KernelDesc,
    mem_kind: hal.MemKind,
    out: anytype,
    label: []const u8,
    r_total: u32,
    m_tokens: u32,
    k_global: u32,
    tp_world: u32,
    tp_rank: u32,
    bench_iters: u32,
    hi2_dump_acc: *std.ArrayList(u8),
) !void {
    const sl = try hi2.computeTpSliceParams(k_global, tp_world, tp_rank);
    var synth = try buildSynthHi2Tensor(allocator, r_total, sl.k_pad, true, r_total +% m_tokens +% tp_rank * 17);
    defer synth.deinit();

    var rep = try hi2.repackHi2Slice(allocator, synth.asRaw());
    defer rep.deinit();

    const x_elems = @as(usize, m_tokens) * sl.k_local;
    const x_host = try allocator.alloc(u16, x_elems);
    defer allocator.free(x_host);
    for (x_host, 0..) |*dst, idx| {
        const f: f64 = 0.35 * @sin(@as(f64, @floatFromInt(idx)) * 0.173) + 0.15 * @cos(@as(f64, @floatFromInt(idx)) * 0.041);
        dst.* = @bitCast(@as(f16, @floatCast(f)));
    }

    const x_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(x_host));
    defer device.freeMem(x_dev);
    const x_rot_dev = try device.allocMem(0, @as(usize, m_tokens) * sl.k_pad * @sizeOf(u16), mem_kind);
    defer device.freeMem(x_rot_dev);
    const ics_dev = if (rep.inv_col_scale) |ics| try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(ics)) else null;
    defer if (ics_dev) |b| device.freeMem(b);

    const w3_dev = if (rep.w_i3.len > 0) try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.w_i3)) else null;
    defer if (w3_dev) |b| device.freeMem(b);
    const w4_dev = if (rep.w_i4.len > 0) try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.w_i4)) else null;
    defer if (w4_dev) |b| device.freeMem(b);
    const w2_dev = if (rep.w_i2.len > 0) try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.w_i2)) else null;
    defer if (w2_dev) |b| device.freeMem(b);

    const rs_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.row_scale_sorted));
    defer device.freeMem(rs_dev);
    const rid_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.row_id));
    defer device.freeMem(rid_dev);
    const cb2_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(&rep.cb2));
    defer device.freeMem(cb2_dev);
    const cb4_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(&rep.cb4));
    defer device.freeMem(cb4_dev);

    const out_elems = @as(usize, m_tokens) * r_total;
    const out_dev = try device.allocMem(0, out_elems * @sizeOf(u16), mem_kind);
    defer device.freeMem(out_dev);

    const fwht_args = FwhtScaleKernelArgs{
        .x_va = x_dev.va,
        .inv_col_scale_va = if (ics_dev) |b| b.va else 0,
        .y_va = x_rot_dev.va,
        .m_tokens = m_tokens,
        .k_local = sl.k_local,
        .k_pad = sl.k_pad,
        .act_offset = sl.act_offset,
        .col_off = sl.col_off,
        .seed = abi.HIX2_SEED_COL,
    };
    const total_waves = m_tokens * (sl.k_pad / 128);
    const fwht_grid_x = (total_waves + 1) / 2;

    const gemv_args = Hi2GemvKernelArgs{
        .x_rot_va = x_rot_dev.va,
        .w_i3_va = if (w3_dev) |b| b.va else 0,
        .w_i4_va = if (w4_dev) |b| b.va else 0,
        .w_i2_va = if (w2_dev) |b| b.va else 0,
        .row_scale_va = rs_dev.va,
        .row_id_va = rid_dev.va,
        .cb2_va = cb2_dev.va,
        .cb4_va = cb4_dev.va,
        .out_va = out_dev.va,
        .cb3_pack = rep.cb3_pack,
        .m_tokens = m_tokens,
        .r_total = r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = sl.k_pad,
    };
    const tiles3 = (rep.c3 + 63) / 64;
    const tiles4 = (rep.c4 + 63) / 64;
    const tiles2 = (rep.c2 + 63) / 64;
    const gemv_grid_x = tiles3 + tiles4 + tiles2;

    const gemv_grid_y = (m_tokens + 3) / 4;
    try device.submitKernel(q, fwht_scale_k, .{ fwht_grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fwht_args), null);
    try device.submitKernel(q, gemv_k, .{ gemv_grid_x, gemv_grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    const y_gpu = try allocator.alloc(u16, out_elems);
    defer allocator.free(y_gpu);
    try device.copyD2H(std.mem.sliceAsBytes(y_gpu), out_dev, 0);

    const y_ref = try allocator.alloc(u16, out_elems);
    defer allocator.free(y_ref);
    try hi2.evalHi2GemvCpuF64(allocator, synth.asRaw(), x_host, m_tokens, sl.k_local, sl.act_offset, sl.col_off, abi.HIX2_SEED_COL, y_ref);

    var max_err: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..out_elems) |i| {
        const gv: f64 = @floatCast(@as(f16, @bitCast(y_gpu[i])));
        const rv: f64 = @floatCast(@as(f16, @bitCast(y_ref[i])));
        const d = gv - rv;
        if (@abs(d) > max_err) max_err = @abs(d);
        diff_sq += d * d;
        ref_sq += rv * rv;
    }
    const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else 0.0;

    try out.print("[PASS] hi2_gemv ({s}, M={d}, R={d} [i3={d},i4={d},i2={d}], k_loc={d}, col_off={d}, act_off={d}, k_pad={d}): max_abs_err={e:.3} rel_l2={e:.3}\n", .{
        label, m_tokens, r_total, rep.c3, rep.c4, rep.c2, sl.k_local, sl.col_off, sl.act_offset, sl.k_pad, max_err, rel_l2,
    });
    if (max_err > 2.0e-3) return error.VerificationFailed;

    try hi2_dump_acc.appendSlice(allocator, std.mem.sliceAsBytes(y_gpu));

    if (bench_iters > 0) {
        // Warmup
        for (0..5) |_| {
            try device.submitKernel(q, gemv_k, .{ gemv_grid_x, gemv_grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        const lat_ns = try allocator.alloc(i64, bench_iters);
        defer allocator.free(lat_ns);
        for (0..bench_iters) |it| {
            const t0 = nowNs();
            try device.submitKernel(q, gemv_k, .{ gemv_grid_x, gemv_grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const t1 = nowNs();
            lat_ns[it] = @intCast(t1 - t0);
        }
        std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
        const p50_us = @as(f64, @floatFromInt(lat_ns[bench_iters / 2])) / 1000.0;
        const p99_us = @as(f64, @floatFromInt(lat_ns[(bench_iters * 99) / 100])) / 1000.0;
        const min_us = @as(f64, @floatFromInt(lat_ns[0])) / 1000.0;
        const moved_bytes: usize = (rep.w_i3.len + rep.w_i4.len + rep.w_i2.len) * 4 + @as(usize, m_tokens) * sl.k_pad * 2 + out_elems * 2;
        const bw_gbs = (@as(f64, @floatFromInt(moved_bytes)) / (p50_us * 1e-6)) / 1.0e9;
        try out.print("[BENCH] hi2_gemv ({s}, {d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us  eff_bw={d:.2} GB/s\n", .{
            label, bench_iters, min_us, p50_us, p99_us, bw_gbs,
        });
    }
}

fn parseBoolToggle(s: []const u8) !bool {
    if (std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) return true;
    if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false") or std.mem.eql(u8, s, "0")) return false;
    return error.InvalidArgs;
}

const ServingSizingInput = struct {
    has_pack: bool,
    pack_payload_bytes: u64 = 0,
    pack_hi2_bytes: u64 = 0,
    pack_dense_i8_bytes: u64 = 0,
    pack_has_dspark: bool = false,
    pack_is_single_copy: bool = false,
    tp_world: u32 = 1,
    rank0_vram_bytes: u64 = 0,
    gpu_mem_utilization: f64 = 0.90,
    kv_mode: kv_conv_pager.KvCacheMode = .int8_per32,
    speculator_mode: continuous_batch.SpeculatorMode = .auto,
    max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS,
    vision_max_cells: ?usize = null,
    explicit_max_seq_len: ?usize = null,
    explicit_kv_blocks: ?usize = null,
    model_cfg: model_config.ModelConfig = .{},
};

const ServingSizingResult = struct {
    max_seq_len: usize,
    blocks_per_visit: usize,
};

fn resolveServingSeqAndKvBlocks(in: ServingSizingInput) ServingSizingResult {
    const fallback_vram: u64 = 32 * @as(u64, 1024 * 1024 * 1024);
    const vram_bytes: u64 = if (in.rank0_vram_bytes > 0) in.rank0_vram_bytes else fallback_vram;
    const util = std.math.clamp(in.gpu_mem_utilization, 0.10, 0.98);
    const budget_bytes: u64 = @intFromFloat(@as(f64, @floatFromInt(vram_bytes)) * util);

    const w: u64 = @max(@as(u64, 1), in.tp_world);
    const mc = in.model_cfg;
    const nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.num_key_value_heads) / @as(usize, @intCast(w)));
    const full_visits: usize = @max(@as(usize, 1), @as(usize, mc.fullAttnVisits()));
    const swa_visits: usize = @intCast(mc.swaVisits());
    const full_blk_bytes_total: u64 = @intCast(full_visits * kv_conv_pager.bytesPerBlock(in.kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE));

    if (!in.has_pack) {
        const seq_len = in.explicit_max_seq_len orelse 4096;
        const default_blks = @max(@as(usize, 512), (seq_len + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16);
        return .{
            .max_seq_len = seq_len,
            .blocks_per_visit = in.explicit_kv_blocks orelse default_blks,
        };
    }

    const saved_hi2: u64 = if (!in.pack_is_single_copy)
        (if (in.pack_hi2_bytes > 0) (in.pack_hi2_bytes * 46) / 100 else (in.pack_payload_bytes * 38) / 100)
    else
        0;
    const effective_pack = in.pack_payload_bytes -| saved_hi2;
    const pack_per_rank: u64 = (effective_pack + w - 1) / w;
    const dense_i8_est: u64 = if (in.pack_dense_i8_bytes > 0)
        in.pack_dense_i8_bytes
    else
        ((2_000 * @as(u64, 1024 * 1024)) / w + 200 * @as(u64, 1024 * 1024));
    const vis_cells: u64 = @intCast(in.vision_max_cells orelse 1024);
    const swa_blk_bytes = kv_conv_pager.bytesPerBlock(in.kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE);
    const swa_per_seq = ((mc.sliding_window_size + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE) * swa_visits * swa_blk_bytes;
    const conv_and_ws_per_seq: usize = 6 * 1024 * 1024;
    const runtime_headroom: u64 =
        1024 * @as(u64, 1024 * 1024) +
        vis_cells * 128 * 1024 +
        @as(u64, @intCast(in.max_active_seqs * (swa_per_seq + conv_and_ws_per_seq)));
    const static_est = pack_per_rank + dense_i8_est + runtime_headroom;
    const avail_kv_bytes: u64 = if (budget_bytes > static_est) budget_bytes - static_est else 256 * @as(u64, 1024 * 1024);

    const use_dspark = in.pack_has_dspark and (in.speculator_mode != .none);
    const mtp_nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.mtp_num_key_value_heads));
    const dspark_reqs: u64 = @intCast(@min(in.max_active_seqs, 8));
    const dspark_blk_bytes: u64 = if (use_dspark)
        dspark_reqs * @as(u64, mtp_nkv_local) * 2 * kv_conv_pager.BLOCK_SIZE * @as(u64, mc.mtp_head_dim) * @sizeOf(u16)
    else
        0;

    if (in.explicit_max_seq_len) |exp_seq| {
        const needed_seq_blks = (exp_seq + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16;
        if (in.explicit_kv_blocks) |exp_blks| {
            return .{ .max_seq_len = exp_seq, .blocks_per_visit = exp_blks };
        }
        const dspark_reserve: u64 = @as(u64, @intCast(needed_seq_blks)) * dspark_blk_bytes;
        const kv_pool_avail: u64 = if (avail_kv_bytes > dspark_reserve) avail_kv_bytes - dspark_reserve else 0;
        const max_fit_blks: usize = @intCast(kv_pool_avail / @max(@as(u64, 1), full_blk_bytes_total));
        const blocks = @max(needed_seq_blks, @min(max_fit_blks, needed_seq_blks * in.max_active_seqs));
        return .{ .max_seq_len = exp_seq, .blocks_per_visit = blocks };
    }

    const per_seq_blk_total: u64 = full_blk_bytes_total + dspark_blk_bytes;
    const fit_blks_u64: u64 = avail_kv_bytes / @max(@as(u64, 1), per_seq_blk_total);
    const model_max_blks: u64 = (mc.max_position_embeddings + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE;
    const clamped_blks: usize = @intCast(std.math.clamp(fit_blks_u64, 32, model_max_blks + 16));
    const max_pos_fit: usize = @min(mc.max_position_embeddings, (clamped_blks -| 16) * kv_conv_pager.BLOCK_SIZE);
    const aligned_seq_len = @max(@as(usize, 128), (max_pos_fit / kv_conv_pager.BLOCK_SIZE) * kv_conv_pager.BLOCK_SIZE);

    if (in.explicit_kv_blocks) |exp_blks| {
        return .{ .max_seq_len = aligned_seq_len, .blocks_per_visit = exp_blks };
    }
    const dspark_reserve: u64 = @as(u64, @intCast(aligned_seq_len / kv_conv_pager.BLOCK_SIZE + 16)) * dspark_blk_bytes;
    const kv_pool_avail: u64 = if (avail_kv_bytes > dspark_reserve) avail_kv_bytes - dspark_reserve else 0;
    const pool_blks: usize = @intCast(@max(@as(u64, clamped_blks), kv_pool_avail / @max(@as(u64, 1), full_blk_bytes_total)));
    return .{
        .max_seq_len = aligned_seq_len,
        .blocks_per_visit = @min(pool_blks, (aligned_seq_len / kv_conv_pager.BLOCK_SIZE + 16) * in.max_active_seqs),
    };
}

fn printUsage(out: anytype) !void {
    try out.print(
        \\hix2 — Zero-ROCm Bare-Metal RDNA2 (gfx1030) Inference Engine
        \\
        \\Serve / Pack (CLI flags override HIX2_* environment variables):
        \\  --serve [<model>]               Start OpenAI + Anthropic io_uring HTTP/SSE server
        \\  --model <org/repo|dir|pack>     HF repo, local HF dir, or .hix2pack (env: HIX2_MODEL)
        \\  --revision <rev>                HF branch/tag/commit (env: HIX2_REVISION, default: main)
        \\  --cache-dir <dir>               HF cache root (env: HIX2_CACHE_DIR / HF_HOME, default: ~/.cache/huggingface)
        \\  --hf-token <token>              HF auth token (env: HF_TOKEN / HUGGING_FACE_HUB_TOKEN)
        \\  --offline                       Use only locally cached HF snapshot (env: HF_HUB_OFFLINE=1)
        \\  --prune-safetensors             Delete *.safetensors after verified pack (env: HIX2_PRUNE_SAFETENSORS=1)
        \\  --served-model-name <name>      Override model id in /v1/models (env: HIX2_SERVED_MODEL_NAME)
        \\  --test-hf <org/repo>            Verify HF Hub HTTPS + config.json without downloading weights
        \\  --host <ip>                     Listen IP (env: HIX2_HOST, default: 0.0.0.0)
        \\  --port <port>                   Listen port (env: HIX2_PORT, default: 8000)
        \\  --pack-file <path>              Load 128 B-aligned .hix2pack model file (env: HIX2_PACK_FILE)
        \\  --tokenizer <path>              Load HuggingFace tokenizer.json (env: HIX2_TOKENIZER)
        \\  --draft-vocab <path|full|none>  Override embedded DSpark 32K hot vocab (env: HIX2_DRAFT_VOCAB)
        \\  --tp <1|2|4>                    Tensor-parallel world size (env: HIX2_TP, default: 1)
        \\  --gpus <csv>                    Comma-separated KFD GPU indices (env: HIX2_GPUS)
        \\  --gpu <n>                       Single GPU index (env: HIX2_GPU, default: 0)
        \\  --max-seq-len <n>               Max KV context (env: HIX2_MAX_SEQ_LEN; default: model max {d} auto-fit to VRAM)
        \\  --kv-cache <fp16|int8>          KV cache precision (env: HIX2_KV_CACHE, default: int8)
        \\  --kv-blocks <n>                 Physical KV blocks per visit (env: HIX2_KV_BLOCKS, default: auto)
        \\  --gpu-memory-utilization <f>    Fraction of GPU VRAM budget for auto-sizing (env: HIX2_GPU_MEMORY_UTILIZATION, default: 0.90)
        \\  --dense-mode <auto|fp16|w8a16>  Decode dense projection precision (env: HIX2_DENSE_MODE, default: auto)
        \\  --moe-prefill-act <int8|fp16>   MoE prefill activation mode on single-copy HI2 weights (env: HIX2_MOE_PREFILL_ACT, default: int8)
        \\  --ple-storage <auto|ram|disk>   Qwen4 PLE n-gram table backing (env: HIX2_PLE_STORAGE, default: auto)
        \\  --speculator <auto|none|dspark> Speculative decoder mode (env: HIX2_SPECULATOR, default: auto)
        \\  --spec-steps <1..7>             Initial DSpark speculative draft tokens (env: HIX2_SPEC_STEPS, default: 3)
        \\  --vcn <auto|off>                VCN 3.0/4.0 hardware JPEG/MJPEG decode (env: HIX2_VCN, default: auto)
        \\  --megakernel <on|off>           Persistent 48-visit decode megakernel (env: HIX2_MEGAKERNEL, default: on)
        \\  --max-active-seqs <1..64>       Max concurrent scheduler slots (env: HIX2_MAX_ACTIVE_SEQS, default: 8)
        \\  --max-snapshots <0..128>        Radix prefix snapshot cache slots (env: HIX2_MAX_SNAPSHOTS, default: 16)
        \\  --prefill-chunk <32..2048>      Chunked prefill token budget (env: HIX2_PREFILL_CHUNK, default: 256 serve / 512 bench)
        \\  --vision-max-cells <16..16384>  ViT cell capacity per request (env: HIX2_VISION_MAX_CELLS)
        \\  --vision-max-images <1..256>    ViT image/frame capacity per request (env: HIX2_VISION_MAX_IMAGES)
        \\  --max-conns <1..1024>           Max HTTP concurrent sockets (env: HIX2_MAX_CONNS, default: 32)
        \\  --max-body-mb <1..512>          Max HTTP request body size in MiB (env: HIX2_MAX_BODY_MB, default: 64)
        \\  --max-header-kb <4..1024>       Max HTTP header size in KiB (env: HIX2_MAX_HEADER_KB, default: 64)
        \\  --hsaco-dir <dir>               Override offline .hsaco kernel directory (env: HIX2_HSACO_DIR)
        \\  --backend <kfd|hip>             HAL backend (env: HIX2_BACKEND, default: kfd; hip native-only for rocprof/rocgdb)
        \\  --pack-model <dir>              Repack safetensors directory into .hix2pack
        \\  --pack-out <path>               Output .hix2pack path (default: /tmp/inkling2-mini-hi2v41.hix2pack)
        \\
        \\Diagnostics / Validation:
        \\  --smoke                         Run KFD doorbell + FWHT-128 + HI2 GEMV smoke checks
        \\  --test-layer0                   Run single-layer Inkling-2-Mini FP64/PyTorch parity suite
        \\  --test-decode | --contract      Run 48-visit decode megakernel & determinism contract suite
        \\  --test-prefill                  Run sdot4 chunked prefill parity & latency suite
        \\  --concurrency | --bench-attn | --bench-decode-l3 | --vision | --bench-sched
        \\  --test-spec [dspark] | --test-loader --model-dir <dir> | --test-real-inkling2 | --test-real-qwen4
        \\  --test-server | --test-p2p | --test-tp | --test-ebpf | --test-hi2v5 | --test-qwen4 | --test-qwen4-e2e
        \\  --prefill-len <n> | --iters <n> | --ref <path>
        \\  -h, --help                      Show this help message
        \\
    , .{cfg.max_position_embeddings});
}

fn loadDsparkKernels(
    io: std.Io,
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !dspark.DsparkKernels {
    var path_buf: [512]u8 = undefined;
    const ds_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_dspark.hsaco", .{hsaco_dir});
    const ds_elf = try std.Io.Dir.cwd().readFileAlloc(io, ds_path, allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(ds_elf);
    const ds_mod = try device.loadHsaco(0, ds_elf);
    return .{
        .mix_rms = try device.getKernel(ds_mod, "hix2_dspark_mix_rms"),
        .embed_block = try device.getKernel(ds_mod, "hix2_dspark_embed_block"),
        .add_rmsnorm = try device.getKernel(ds_mod, "hix2_dspark_add_rmsnorm"),
        .silu_mul = try device.getKernel(ds_mod, "hix2_dspark_silu_mul"),
        .linear = try device.getKernel(ds_mod, "hix2_dspark_linear"),
        .qkv_prep = try device.getKernel(ds_mod, "hix2_dspark_qkv_prep"),
        .attn_split = try device.getKernel(ds_mod, "hix2_dspark_attn_split"),
        .attn_combine = try device.getKernel(ds_mod, "hix2_dspark_attn_combine"),
        .markov_step = try device.getKernel(ds_mod, "hix2_dspark_markov_step"),
        .head_logits = try device.getKernel(ds_mod, "hix2_dspark_head_logits"),
        .argmax = try device.getKernel(ds_mod, "hix2_dspark_argmax"),
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var backend_kind: hal.BackendKind = .kfd_aql;
    var gpu_idx: u32 = 0;
    var hsaco_dir_opt: ?[]const u8 = null;
    var iters: u32 = 200;
    var explicit_smoke = false;
    var ref_path: ?[]const u8 = null;
    var run_test_layer0 = false;
    var run_test_decode = false;
    var run_contract = false;
    var run_concurrency = false;
    var run_bench_attn = false;
    var run_bench_decode_l3 = false;
    var run_test_prefill = false;
    var test_spec: ?continuous_batch.SpeculatorKind = null;
    var run_vision = false;
    var draft_vocab_path: ?[]const u8 = null;
    var prefill_len: usize = 16384;
    var prefill_chunk_opt: ?usize = null;
    var run_test_loader = false;
    var model_dir_path: ?[]const u8 = null;
    var tokenizer_path: ?[]const u8 = null;
    var run_bench_sched = false;
    var run_test_server = false;
    var run_serve = false;
    var run_test_real_inkling2 = false;
    var run_test_real_qwen4 = false;
    var pack_model_dir: ?[]const u8 = null;
    var pack_out_path: ?[]const u8 = null;
    var pack_file_path: ?[]const u8 = null;
    var model_spec: ?[]const u8 = null;
    var revision_opt: ?[]const u8 = null;
    var cache_dir_opt: ?[]const u8 = null;
    var hf_token_opt: ?[]const u8 = null;
    var offline_mode: bool = false;
    var prune_safetensors: bool = false;
    var served_model_name_opt: ?[]const u8 = null;
    var test_hf_repo: ?[]const u8 = null;
    var serve_host: []const u8 = "0.0.0.0";
    var serve_port: u16 = 8000;
    var max_seq_len_opt: ?usize = null;
    var kv_blocks_opt: ?usize = null;
    var gpu_mem_util: f64 = 0.90;
    var kv_cache_mode: kv_conv_pager.KvCacheMode = .int8_per32;
    var dense_mode: continuous_batch.DenseMode = .auto;
    var moe_prefill_act: continuous_batch.MoePrefillAct = .int8;
    var ple_storage: qwen4_runner.PleStorageMode = .auto;
    var speculator_mode: continuous_batch.SpeculatorMode = .auto;
    var spec_steps: u32 = 3;
    var vcn_mode: continuous_batch.VcnMode = .auto;
    var enable_megakernel: bool = true;
    var max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS;
    var max_snapshots: usize = continuous_batch.DEFAULT_MAX_SNAPSHOTS;
    var vision_max_cells_opt: ?usize = null;
    var vision_max_images_opt: ?usize = null;
    var max_conns: usize = io_uring_http.MAX_CONNS;
    var max_body_mb: usize = io_uring_http.MAX_BODY_BYTES / (1024 * 1024);
    var max_header_kb: usize = io_uring_http.MAX_HEADER_BYTES / 1024;
    var tp_world: u32 = 1;
    var gpus_csv: ?[]const u8 = null;
    var run_test_p2p = false;
    var run_test_tp = false;
    var run_test_ebpf = false;
    var run_test_hi2v5 = false;
    var run_test_qwen4 = false;
    var run_test_qwen4_e2e = false;

    // Populate defaults from HIX2_* environment variables (CLI flags override these).
    const em = init.environ_map;
    if (em.get("HIX2_HOST")) |v| if (v.len > 0) {
        serve_host = v;
    };
    if (em.get("HIX2_PORT")) |v| if (v.len > 0) {
        serve_port = std.fmt.parseInt(u16, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_PACK_FILE")) |v| if (v.len > 0) {
        pack_file_path = v;
    };
    if (em.get("HIX2_MODEL")) |v| if (v.len > 0) {
        model_spec = v;
    };
    if (em.get("HIX2_REVISION")) |v| if (v.len > 0) {
        revision_opt = v;
    };
    if (em.get("HIX2_SERVED_MODEL_NAME")) |v| if (v.len > 0) {
        served_model_name_opt = v;
    };
    if (em.get("HF_HUB_OFFLINE")) |v| if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true")) {
        offline_mode = true;
    };
    if (em.get("HIX2_OFFLINE")) |v| if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true")) {
        offline_mode = true;
    };
    if (em.get("HIX2_PRUNE_SAFETENSORS")) |v| if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true")) {
        prune_safetensors = true;
    };
    if (em.get("HIX2_TOKENIZER")) |v| if (v.len > 0) {
        tokenizer_path = v;
    };
    if (em.get("HIX2_DRAFT_VOCAB")) |v| if (v.len > 0) {
        draft_vocab_path = v;
    };
    if (em.get("HIX2_HSACO_DIR")) |v| if (v.len > 0) {
        hsaco_dir_opt = v;
    };
    if (em.get("HIX2_BACKEND")) |v| if (v.len > 0) {
        if (std.mem.eql(u8, v, "kfd")) {
            backend_kind = .kfd_aql;
        } else if (std.mem.eql(u8, v, "hip")) {
            backend_kind = .hip_thin;
        } else return error.InvalidArgs;
    };
    if (em.get("HIX2_TP")) |v| if (v.len > 0) {
        tp_world = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_GPU")) |v| if (v.len > 0) {
        gpu_idx = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
    };
    if (em.get("HIX2_GPUS")) |v| if (v.len > 0) {
        gpus_csv = v;
    };
    if (em.get("HIX2_MAX_SEQ_LEN")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 128) return error.InvalidArgs;
        max_seq_len_opt = parsed;
    };
    if (em.get("HIX2_KV_CACHE")) |v| if (v.len > 0) {
        if (std.mem.eql(u8, v, "fp16")) {
            kv_cache_mode = .fp16;
        } else if (std.mem.eql(u8, v, "int8")) {
            kv_cache_mode = .int8_per32;
        } else return error.InvalidArgs;
    };
    if (em.get("HIX2_KV_BLOCKS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 16) return error.InvalidArgs;
        kv_blocks_opt = parsed;
    };
    if (em.get("HIX2_GPU_MEMORY_UTILIZATION")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseFloat(f64, v) catch return error.InvalidArgs;
        if (parsed < 0.10 or parsed > 0.98) return error.InvalidArgs;
        gpu_mem_util = parsed;
    };
    if (em.get("HIX2_DENSE_MODE")) |v| if (v.len > 0) {
        dense_mode = try continuous_batch.parseDenseMode(v);
    };
    if (em.get("HIX2_MOE_PREFILL_ACT")) |v| if (v.len > 0) {
        moe_prefill_act = try continuous_batch.parseMoePrefillAct(v);
    };
    if (em.get("HIX2_PLE_STORAGE")) |v| if (v.len > 0) {
        ple_storage = try qwen4_runner.parsePleStorageMode(v);
    };
    if (em.get("HIX2_SPECULATOR")) |v| if (v.len > 0) {
        speculator_mode = try continuous_batch.parseSpeculatorMode(v);
    };
    if (em.get("HIX2_SPEC_STEPS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(u32, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 7) return error.InvalidArgs;
        spec_steps = parsed;
    };
    if (em.get("HIX2_VCN")) |v| if (v.len > 0) {
        vcn_mode = try continuous_batch.parseVcnMode(v);
    };
    if (em.get("HIX2_MEGAKERNEL")) |v| if (v.len > 0) {
        enable_megakernel = try parseBoolToggle(v);
    };
    if (em.get("HIX2_MAX_ACTIVE_SEQS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > continuous_batch.MAX_ACTIVE_SEQS_LIMIT) return error.InvalidArgs;
        max_active_seqs = parsed;
    };
    if (em.get("HIX2_MAX_SNAPSHOTS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed > continuous_batch.MAX_SNAPSHOTS_LIMIT) return error.InvalidArgs;
        max_snapshots = parsed;
    };
    if (em.get("HIX2_PREFILL_CHUNK")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 32 or parsed > 2048) return error.InvalidArgs;
        prefill_chunk_opt = parsed;
    };
    if (em.get("HIX2_VISION_MAX_CELLS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 16 or parsed > 16384) return error.InvalidArgs;
        vision_max_cells_opt = parsed;
    };
    if (em.get("HIX2_VISION_MAX_IMAGES")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 256) return error.InvalidArgs;
        vision_max_images_opt = parsed;
    };
    if (em.get("HIX2_MAX_CONNS")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 1024) return error.InvalidArgs;
        max_conns = parsed;
    };
    if (em.get("HIX2_MAX_BODY_MB")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed == 0 or parsed > 512) return error.InvalidArgs;
        max_body_mb = parsed;
    };
    if (em.get("HIX2_MAX_HEADER_KB")) |v| if (v.len > 0) {
        const parsed = std.fmt.parseInt(usize, v, 10) catch return error.InvalidArgs;
        if (parsed < 4 or parsed > 1024) return error.InvalidArgs;
        max_header_kb = parsed;
    };

    var arg_it = std.process.Args.iterate(init.minimal.args);
    _ = arg_it.next(); // argv[0]
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try printUsage(out);
            return;
        } else if (std.mem.eql(u8, arg, "--backend")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            if (std.mem.eql(u8, v, "kfd")) {
                backend_kind = .kfd_aql;
            } else if (std.mem.eql(u8, v, "hip")) {
                backend_kind = .hip_thin;
            } else {
                return error.InvalidArgs;
            }
        } else if (std.mem.eql(u8, arg, "--gpu")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            gpu_idx = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--hsaco-dir")) {
            hsaco_dir_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--iters")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            iters = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--smoke")) {
            explicit_smoke = true;
        } else if (std.mem.eql(u8, arg, "--ref")) {
            ref_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-layer0")) {
            run_test_layer0 = true;
        } else if (std.mem.eql(u8, arg, "--test-decode")) {
            run_test_decode = true;
        } else if (std.mem.eql(u8, arg, "--contract")) {
            run_contract = true;
        } else if (std.mem.eql(u8, arg, "--concurrency")) {
            run_concurrency = true;
        } else if (std.mem.eql(u8, arg, "--bench-attn")) {
            run_bench_attn = true;
        } else if (std.mem.eql(u8, arg, "--bench-decode-l3")) {
            run_bench_decode_l3 = true;
        } else if (std.mem.eql(u8, arg, "--test-prefill")) {
            run_test_prefill = true;
        } else if (std.mem.eql(u8, arg, "--test-spec")) {
            var look = arg_it;
            if (look.next()) |peek| {
                if (!std.mem.startsWith(u8, peek, "-")) {
                    _ = arg_it.next();
                    test_spec = continuous_batch.parseSpeculatorKind(peek) catch {
                        try out.print("Error: unknown --test-spec '{s}' (supported: dspark)\n", .{peek});
                        return error.InvalidArgs;
                    };
                    continue;
                }
            }
            test_spec = .dspark;
        } else if (std.mem.eql(u8, arg, "--vision")) {
            run_vision = true;
        } else if (std.mem.eql(u8, arg, "--draft-vocab")) {
            draft_vocab_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--prefill-len")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            prefill_len = try std.fmt.parseInt(usize, v, 10);
        } else if (std.mem.eql(u8, arg, "--prefill-chunk")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, v, 10);
            if (parsed < 32 or parsed > 2048) return error.InvalidArgs;
            prefill_chunk_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--test-loader")) {
            run_test_loader = true;
        } else if (std.mem.eql(u8, arg, "--model-dir")) {
            model_dir_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--tokenizer")) {
            tokenizer_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-model")) {
            pack_model_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-out")) {
            pack_out_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--pack-file")) {
            pack_file_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--model")) {
            model_spec = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--revision")) {
            revision_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--cache-dir")) {
            cache_dir_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--hf-token")) {
            hf_token_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--offline")) {
            offline_mode = true;
        } else if (std.mem.eql(u8, arg, "--prune-safetensors")) {
            prune_safetensors = true;
        } else if (std.mem.eql(u8, arg, "--served-model-name")) {
            served_model_name_opt = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-hf")) {
            test_hf_repo = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-real-inkling2")) {
            run_test_real_inkling2 = true;
        } else if (std.mem.eql(u8, arg, "--test-real-qwen4")) {
            run_test_real_qwen4 = true;
        } else if (std.mem.eql(u8, arg, "--bench-sched")) {
            run_bench_sched = true;
        } else if (std.mem.eql(u8, arg, "--test-server")) {
            run_test_server = true;
        } else if (std.mem.eql(u8, arg, "--serve")) {
            run_serve = true;
            var look = arg_it;
            if (look.next()) |peek| {
                if (!std.mem.startsWith(u8, peek, "-")) {
                    _ = arg_it.next();
                    model_spec = peek;
                }
            }
        } else if (std.mem.eql(u8, arg, "--host")) {
            serve_host = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--port")) {
            const pv = arg_it.next() orelse return error.InvalidArgs;
            serve_port = try std.fmt.parseInt(u16, pv, 10);
        } else if (std.mem.eql(u8, arg, "--max-seq-len")) {
            const msv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, msv, 10);
            if (parsed < 128) return error.InvalidArgs;
            max_seq_len_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--kv-blocks")) {
            const kvbv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, kvbv, 10);
            if (parsed < 16) return error.InvalidArgs;
            kv_blocks_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--gpu-memory-utilization")) {
            const gmuv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseFloat(f64, gmuv);
            if (parsed < 0.10 or parsed > 0.98) return error.InvalidArgs;
            gpu_mem_util = parsed;
        } else if (std.mem.eql(u8, arg, "--kv-cache")) {
            const kvv = arg_it.next() orelse return error.InvalidArgs;
            if (std.mem.eql(u8, kvv, "fp16")) {
                kv_cache_mode = .fp16;
            } else if (std.mem.eql(u8, kvv, "int8")) {
                kv_cache_mode = .int8_per32;
            } else {
                return error.InvalidArgs;
            }
        } else if (std.mem.eql(u8, arg, "--dense-mode")) {
            const dv = arg_it.next() orelse return error.InvalidArgs;
            dense_mode = continuous_batch.parseDenseMode(dv) catch {
                try out.print("Error: unknown --dense-mode '{s}' (expected auto, fp16, or w8a16)\n", .{dv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--moe-prefill-act")) {
            const mv = arg_it.next() orelse return error.InvalidArgs;
            moe_prefill_act = continuous_batch.parseMoePrefillAct(mv) catch {
                try out.print("Error: unknown --moe-prefill-act '{s}' (expected int8 or fp16)\n", .{mv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--ple-storage")) {
            const pv = arg_it.next() orelse return error.InvalidArgs;
            ple_storage = qwen4_runner.parsePleStorageMode(pv) catch {
                try out.print("Error: unknown --ple-storage '{s}' (expected auto, ram, or disk)\n", .{pv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--speculator")) {
            const sv = arg_it.next() orelse return error.InvalidArgs;
            speculator_mode = continuous_batch.parseSpeculatorMode(sv) catch {
                try out.print("Error: unknown --speculator '{s}' (expected auto, none, or dspark)\n", .{sv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--spec-steps")) {
            const ssv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(u32, ssv, 10);
            if (parsed == 0 or parsed > 7) return error.InvalidArgs;
            spec_steps = parsed;
        } else if (std.mem.eql(u8, arg, "--vcn")) {
            const vv = arg_it.next() orelse return error.InvalidArgs;
            vcn_mode = continuous_batch.parseVcnMode(vv) catch {
                try out.print("Error: unknown --vcn '{s}' (expected auto or off)\n", .{vv});
                return error.InvalidArgs;
            };
        } else if (std.mem.eql(u8, arg, "--megakernel")) {
            const mv = arg_it.next() orelse return error.InvalidArgs;
            enable_megakernel = try parseBoolToggle(mv);
        } else if (std.mem.eql(u8, arg, "--max-active-seqs")) {
            const masv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, masv, 10);
            if (parsed == 0 or parsed > continuous_batch.MAX_ACTIVE_SEQS_LIMIT) return error.InvalidArgs;
            max_active_seqs = parsed;
        } else if (std.mem.eql(u8, arg, "--max-snapshots")) {
            const msnv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, msnv, 10);
            if (parsed > continuous_batch.MAX_SNAPSHOTS_LIMIT) return error.InvalidArgs;
            max_snapshots = parsed;
        } else if (std.mem.eql(u8, arg, "--vision-max-cells")) {
            const vmcv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, vmcv, 10);
            if (parsed < 16 or parsed > 16384) return error.InvalidArgs;
            vision_max_cells_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--vision-max-images")) {
            const vmiv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, vmiv, 10);
            if (parsed == 0 or parsed > 256) return error.InvalidArgs;
            vision_max_images_opt = parsed;
        } else if (std.mem.eql(u8, arg, "--max-conns")) {
            const mcv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, mcv, 10);
            if (parsed == 0 or parsed > 1024) return error.InvalidArgs;
            max_conns = parsed;
        } else if (std.mem.eql(u8, arg, "--max-body-mb")) {
            const mbv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, mbv, 10);
            if (parsed == 0 or parsed > 512) return error.InvalidArgs;
            max_body_mb = parsed;
        } else if (std.mem.eql(u8, arg, "--max-header-kb")) {
            const mhv = arg_it.next() orelse return error.InvalidArgs;
            const parsed = try std.fmt.parseInt(usize, mhv, 10);
            if (parsed < 4 or parsed > 1024) return error.InvalidArgs;
            max_header_kb = parsed;
        } else if (std.mem.eql(u8, arg, "--tp")) {
            const tv = arg_it.next() orelse return error.InvalidArgs;
            tp_world = try std.fmt.parseInt(u32, tv, 10);
        } else if (std.mem.eql(u8, arg, "--gpus")) {
            gpus_csv = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--test-p2p")) {
            run_test_p2p = true;
        } else if (std.mem.eql(u8, arg, "--test-tp")) {
            run_test_tp = true;
        } else if (std.mem.eql(u8, arg, "--test-ebpf")) {
            run_test_ebpf = true;
        } else if (std.mem.eql(u8, arg, "--test-hi2v5")) {
            run_test_hi2v5 = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4")) {
            run_test_qwen4 = true;
        } else if (std.mem.eql(u8, arg, "--test-qwen4-e2e")) {
            run_test_qwen4_e2e = true;
        } else {
            try out.print("Unknown argument: {s} (use --help)\n", .{arg});
            return error.InvalidArgs;
        }
    }

    const run_smoke = explicit_smoke or (!run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e and !run_test_loader and pack_model_dir == null and test_hf_repo == null);

    if (test_hf_repo) |hf_repo| {
        try model_resolver.runHfSelfTest(allocator, io, em, hf_repo, revision_opt, hf_token_opt, cache_dir_opt, out);
        if (!run_smoke and !run_test_loader and !run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e and pack_model_dir == null) {
            return;
        }
    }

    if (pack_model_dir) |pmd| {
        const pout = pack_out_path orelse "/tmp/inkling2-mini-hi2v41.hix2pack";
        const hdr = try hix2pack.packCheckpointAtomic(allocator, pmd, pout, out);
        try out.print("[PASS] pack_model ({s} -> {s}): entries={d} payload_bytes={d} flags=0x{x} layout=single-copy\n", .{
            pmd, pout, hdr.num_entries, hdr.payload_bytes, hdr.meta.flags,
        });
        if (prune_safetensors) {
            const st = try model_resolver.pruneSafetensorsInDir(allocator, io, pmd, pout);
            try out.print("[prune] removed {d} safetensors file(s), freed {d} MiB\n", .{ st.files_removed, st.bytes_freed / (1024 * 1024) });
        }
        try out.flush();
        if (!run_smoke and !run_test_loader and !run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e) {
            return;
        }
        if (pack_file_path == null) pack_file_path = pout;
    }

    if (run_test_loader) {
        try pack_inkling2.runLoaderSelfTest(allocator, model_dir_path, out);
        if (tokenizer_path) |tp| {
            try tokenizer.runTokenizerSelfTest(allocator, tp, out);
        }
        if (!run_smoke and !run_test_layer0 and !run_test_decode and !run_contract and !run_concurrency and !run_bench_attn and !run_bench_decode_l3 and !run_test_prefill and test_spec == null and !run_vision and !run_bench_sched and !run_test_server and !run_serve and !run_test_real_inkling2 and !run_test_real_qwen4 and !run_test_p2p and !run_test_tp and !run_test_ebpf and !run_test_hi2v5 and !run_test_qwen4 and !run_test_qwen4_e2e) {
            return;
        }
    }

    const hsaco_dir: []const u8 = hsaco_dir_opt orelse blk: {
        if (std.Io.Dir.cwd().statFile(io, "zig-out/hsaco/doorbell_ping.hsaco", .{})) |_| {
            break :blk "zig-out/hsaco";
        } else |_| {}
        if (std.Io.Dir.cwd().statFile(io, "/opt/hix2/hsaco/doorbell_ping.hsaco", .{})) |_| {
            break :blk "/opt/hix2/hsaco";
        } else |_| {}
        break :blk "zig-out/hsaco";
    };

    var gpu_list = std.ArrayList(u32).empty;
    defer gpu_list.deinit(allocator);
    if (gpus_csv) |csv| {
        var it_g = std.mem.splitScalar(u8, csv, ',');
        while (it_g.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t");
            if (trimmed.len == 0) continue;
            try gpu_list.append(allocator, try std.fmt.parseInt(u32, trimmed, 10));
        }
        if (gpu_list.items.len == 0) return error.InvalidArgs;
        if (tp_world == 1 and gpu_list.items.len > 1) {
            tp_world = @intCast(gpu_list.items.len);
        } else if (tp_world > 1 and gpu_list.items.len != tp_world) {
            try out.print("Error: --tp {d} does not match --gpus count {d}\n", .{ tp_world, gpu_list.items.len });
            return error.InvalidArgs;
        }
        gpu_idx = gpu_list.items[0];
    } else {
        if (tp_world == 0 or tp_world > 8) return error.InvalidArgs;
        for (0..tp_world) |r| {
            try gpu_list.append(allocator, gpu_idx + @as(u32, @intCast(r)));
        }
    }

    const device = switch (backend_kind) {
        .kfd_aql => (try kfd_aql.KfdAql.create(allocator)).halHandle(),
        .hip_thin => (try hip_thin.HipThin.create(allocator)).halHandle(),
    };
    defer device.deinit();

    const topo = try device.initDevices(gpu_list.items);
    if (topo.num_gpus == 1) {
        try out.print("[hix2-smoke] backend={s} gpu={d} gpu_id={d} drm=renderD{d} simd={d}\n", .{
            @tagName(backend_kind),
            gpu_idx,
            topo.gpus[0].gpu_id,
            topo.gpus[0].drm_render_minor,
            topo.gpus[0].simd_count,
        });
    } else {
        try out.print("[hix2-smoke] backend={s} tp={d} gpus=", .{ @tagName(backend_kind), topo.num_gpus });
        for (0..topo.num_gpus) |r| {
            try out.print("{d}(id={d},bus=0x{x}){s}", .{
                gpu_list.items[r],
                topo.gpus[r].gpu_id,
                (topo.gpus[r].location_id >> 8) & 0xFF,
                if (r + 1 < topo.num_gpus) "," else "\n",
            });
        }
    }

    if (backend_kind == .kfd_aql) {
        const zero_rocm = try checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
    }

    const ev_before = readEvictedMs(io, allocator);

    const q = try device.createQueue(0, .high);
    defer device.destroyQueue(q);

    const mem_kind: hal.MemKind = if (backend_kind == .kfd_aql) .host_vram_bar else .device_cached;
    var sig = try device.allocSignal(0);
    defer device.freeSignal(0, sig);

    try device.submitBarrier(q, &.{}, &sig);
    try device.waitSignal(q, &sig, 5_000_000_000);

    var path_buf: [512]u8 = undefined;
    var fwht_scale_k_opt: ?hal.KernelDesc = null;
    var gemv_k_opt: ?hal.KernelDesc = null;

    const need_p1b_or_later = run_test_layer0 or run_test_decode or run_test_prefill or run_contract or run_concurrency or run_bench_decode_l3 or (test_spec != null) or run_bench_sched or run_test_server or run_serve or run_test_real_inkling2 or run_test_real_qwen4;
    if (run_smoke or need_p1b_or_later) {
        const fwht_path = try std.fmt.bufPrint(&path_buf, "{s}/fwht128_dpp.hsaco", .{hsaco_dir});
        const fwht_elf = try std.Io.Dir.cwd().readFileAlloc(io, fwht_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(fwht_elf);
        const fwht_mod = try device.loadHsaco(0, fwht_elf);
        const fwht_k = try device.getKernel(fwht_mod, "hix2_fwht128_f16");
        const fwht_scale_k = try device.getKernel(fwht_mod, "hix2_fwht128_scale_f16");

        const gemv_path = try std.fmt.bufPrint(&path_buf, "{s}/hi2_gemv.hsaco", .{hsaco_dir});
        const gemv_elf = try std.Io.Dir.cwd().readFileAlloc(io, gemv_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(gemv_elf);
        const gemv_mod = try device.loadHsaco(0, gemv_elf);
        const gemv_k = try device.getKernel(gemv_mod, "hix2_hi2_gemv_f16");

        fwht_scale_k_opt = fwht_scale_k;
        gemv_k_opt = gemv_k;

        if (run_smoke) {
            const ping_path = try std.fmt.bufPrint(&path_buf, "{s}/doorbell_ping.hsaco", .{hsaco_dir});
            const ping_elf = try std.Io.Dir.cwd().readFileAlloc(io, ping_path, allocator, .limited(8 * 1024 * 1024));
            defer allocator.free(ping_elf);
            const ping_mod = try device.loadHsaco(0, ping_elf);
            const ping_k = try device.getKernel(ping_mod, "hix2_doorbell_ping");

            // Test 1: Bare-metal AQL doorbell_ping + N-iter latency benchmark
            const ping_buf = try device.allocMem(0, 4096, mem_kind);
            defer device.freeMem(ping_buf);

            for (0..10) |w| {
                const val: u64 = 0xCAFE_0000 + w;
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = val };
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                var got: u64 = 0;
                try device.copyD2H(std.mem.asBytes(&got), ping_buf, 0);
                if (got != val + 1) {
                    try out.print("FAIL doorbell_ping: expected {x}, got {x}\n", .{ val + 1, got });
                    return error.VerificationFailed;
                }
            }

            const lat_ns = try allocator.alloc(i64, iters);
            defer allocator.free(lat_ns);
            for (0..iters) |it| {
                const args = abi.Hix2PingArgs{ .out_va = ping_buf.va, .val = it };
                const t0 = nowNs();
                try device.submitKernel(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&args), &sig);
                try device.waitSignal(q, &sig, 5_000_000_000);
                const t1 = nowNs();
                lat_ns[it] = @intCast(t1 - t0);
            }
            var got_last: u64 = 0;
            try device.copyD2H(std.mem.asBytes(&got_last), ping_buf, 0);
            if (got_last != iters) return error.VerificationFailed;

            std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
            const p50_us = @as(f64, @floatFromInt(lat_ns[iters / 2])) / 1000.0;
            const p99_us = @as(f64, @floatFromInt(lat_ns[(iters * 99) / 100])) / 1000.0;
            const min_us = @as(f64, @floatFromInt(lat_ns[0])) / 1000.0;
            try out.print("[PASS] doorbell_ping ({d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us\n", .{
                iters, min_us, p50_us, p99_us,
            });

            // Test 2: HI2 v4.1 1D FWHT-128 parity (num_tiles=64, col_off=384)
            const num_tiles: u32 = 64;
            const n_elems: usize = @as(usize, num_tiles) * 128;
            const col_off: u32 = 384;
            const buf_bytes = n_elems * @sizeOf(u16);

            const x_host = try allocator.alloc(u16, n_elems);
            defer allocator.free(x_host);
            const y_gpu = try allocator.alloc(u16, n_elems);
            defer allocator.free(y_gpu);
            const y_ref = try allocator.alloc(u16, n_elems);
            defer allocator.free(y_ref);

            for (0..n_elems) |i| {
                const f: f64 = @sin(@as(f64, @floatFromInt(i)) * 0.137) * 1.75 + @cos(@as(f64, @floatFromInt(i)) * 0.031) * 0.5;
                x_host[i] = @bitCast(@as(f16, @floatCast(f)));
            }

            const x_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(x_host));
            defer device.freeMem(x_dev);
            const y_dev = try device.allocMem(0, buf_bytes, mem_kind);
            defer device.freeMem(y_dev);

            const fargs = abi.Hix2Fwht128Args{
                .x_va = x_dev.va,
                .y_va = y_dev.va,
                .num_tiles = num_tiles,
                .col_off = col_off,
                .seed = abi.HIX2_SEED_COL,
                .pad = 0,
            };
            const grid_x = (num_tiles + 1) / 2;
            try device.submitKernel(q, fwht_k, .{ grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fargs), &sig);
            try device.waitSignal(q, &sig, 5_000_000_000);
            try device.copyD2H(std.mem.sliceAsBytes(y_gpu), y_dev, 0);

            fwht128CpuF64(x_host, y_ref, num_tiles, col_off, abi.HIX2_SEED_COL);

            var max_err: f64 = 0.0;
            var diff_bits: usize = 0;
            for (0..n_elems) |i| {
                const gv: f64 = @floatCast(@as(f16, @bitCast(y_gpu[i])));
                const rv: f64 = @floatCast(@as(f16, @bitCast(y_ref[i])));
                const err = @abs(gv - rv);
                if (err > max_err) max_err = err;
                if (y_gpu[i] != y_ref[i]) diff_bits += 1;
            }
            try out.print("[PASS] fwht128_dpp ({d} elems, col_off={d}): max_abs_err_vs_f64={e:.3} (fp16_ulp_diff_elems={d}/{d})\n", .{
                n_elems, col_off, max_err, diff_bits, n_elems,
            });
            if (max_err > 2.0e-3) return error.VerificationFailed;

            // Tests 3 & 4: Phase 1A HI2 v4.1 Mixed-Width GEMV + TP-Sharded down_proj
            var hi2_dump_acc = std.ArrayList(u8).empty;
            defer hi2_dump_acc.deinit(allocator);

            try runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m1", 2304, 1, 2304, 1, 0, iters, &hi2_dump_acc);
            try runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "gate_up_m8", 2304, 8, 2304, 1, 0, @min(iters, 50), &hi2_dump_acc);
            try runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp2_r1", 2304, 1, 1152, 2, 1, 0, &hi2_dump_acc);
            try runHi2GemvCase(allocator, device, q, &sig, fwht_scale_k, gemv_k, mem_kind, out, "down_tp4_r3", 2304, 1, 1152, 4, 3, 0, &hi2_dump_acc);
        }
    }

    // -----------------------------------------------------------------------
    // Tests 5 & 6: Phase 1B & Phase 2 Inkling-2-Mini 48-Visit Decode Megakernel
    // -----------------------------------------------------------------------
    if (need_p1b_or_later) {
        const common_path = try std.fmt.bufPrint(&path_buf, "{s}/common_ops.hsaco", .{hsaco_dir});
        const common_elf = try std.Io.Dir.cwd().readFileAlloc(io, common_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(common_elf);
        const common_mod = try device.loadHsaco(0, common_elf);

        const glue_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_glue.hsaco", .{hsaco_dir});
        const glue_elf = try std.Io.Dir.cwd().readFileAlloc(io, glue_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(glue_elf);
        const glue_mod = try device.loadHsaco(0, glue_elf);

        const attn_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_attn.hsaco", .{hsaco_dir});
        const attn_elf = try std.Io.Dir.cwd().readFileAlloc(io, attn_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(attn_elf);
        const attn_mod = try device.loadHsaco(0, attn_elf);

        const moe_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_moe_ops.hsaco", .{hsaco_dir});
        const moe_elf = try std.Io.Dir.cwd().readFileAlloc(io, moe_path, allocator, .limited(8 * 1024 * 1024));
        defer allocator.free(moe_elf);
        const moe_mod = try device.loadHsaco(0, moe_elf);

        const p1b_k = layer0.Phase1BKernels{
            .fwht_scale = fwht_scale_k_opt.?,
            .hi2_gemv = gemv_k_opt.?,
            .rms_norm = try device.getKernel(common_mod, "hix2_rms_norm_f32_to_f16"),
            .attn_res = try device.getKernel(glue_mod, "hix2_attn_res_f32"),
            .msg_gate_down = try device.getKernel(glue_mod, "hix2_msg_gate_down_f32"),
            .msg_gate_mix = try device.getKernel(glue_mod, "hix2_msg_gate_mix_f32"),
            .sconv = try device.getKernel(glue_mod, "hix2_sconv_f32"),
            .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
            .kv_prep = try device.getKernel(attn_mod, "hix2_kv_prep_f16"),
            .rel_attn = try device.getKernel(attn_mod, "hix2_rel_attn_decode_f16"),
            .router = try device.getKernel(moe_mod, "hix2_moe_router_topk8_f32"),
            .swiglu = try device.getKernel(moe_mod, "hix2_softcapped_swiglu_f16"),
            .moe_accum = try device.getKernel(common_mod, "hix2_moe_weighted_accum_f32"),
        };

        if (run_test_layer0) {
            var layer0_dump_acc = std.ArrayList(u8).empty;
            defer layer0_dump_acc.deinit(allocator);
            try layer0.runPhase1BSuite(allocator, io, device, q, &sig, p1b_k, mem_kind, out, &layer0_dump_acc, ref_path);
        }

        if (run_test_decode or run_contract) {
            const pa_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_paged_attn.hsaco", .{hsaco_dir});
            const pa_elf = try std.Io.Dir.cwd().readFileAlloc(io, pa_path, allocator, .limited(8 * 1024 * 1024));
            defer allocator.free(pa_elf);
            const pa_mod = try device.loadHsaco(0, pa_elf);

            const mega_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_megakernel.hsaco", .{hsaco_dir});
            const mega_elf = try std.Io.Dir.cwd().readFileAlloc(io, mega_path, allocator, .limited(16 * 1024 * 1024));
            defer allocator.free(mega_elf);
            const mega_mod = try device.loadHsaco(0, mega_elf);

            const p2_k = decode.Phase2Kernels{
                .kv_prep_paged = try device.getKernel(pa_mod, "hix2_kv_prep_paged_f16"),
                .rel_attn_split = try device.getKernel(pa_mod, "hix2_rel_attn_split_paged"),
                .rel_attn_reduce = try device.getKernel(pa_mod, "hix2_rel_attn_split_reduce"),
                .decode_megakernel = try device.getKernel(mega_mod, "hix2_decode_megakernel"),
                .fwht_scale = p1b_k.fwht_scale,
                .hi2_gemv = p1b_k.hi2_gemv,
                .rms_norm = p1b_k.rms_norm,
                .attn_res = p1b_k.attn_res,
                .msg_gate_down = p1b_k.msg_gate_down,
                .msg_gate_mix = p1b_k.msg_gate_mix,
                .sconv = p1b_k.sconv,
                .dense_gemv = p1b_k.dense_gemv,
                .router = p1b_k.router,
                .swiglu = p1b_k.swiglu,
                .moe_accum = p1b_k.moe_accum,
            };

            if (run_test_decode) {
                var phase2_dump_acc = std.ArrayList(u8).empty;
                defer phase2_dump_acc.deinit(allocator);
                try decode.runPhase2Suite(allocator, io, device, q, &sig, p2_k, mem_kind, out, &phase2_dump_acc, ref_path);
            }

            if (run_contract) {
                try decode.runContractSuite(allocator, io, device, q, &sig, p2_k, mem_kind, out);
            }
        }

        if (run_test_prefill or test_spec != null or run_bench_sched or run_test_server or run_serve or run_test_real_inkling2 or run_test_real_qwen4) {
            var p3_k = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);

            if (run_test_prefill) {
                var phase3_dump_acc = std.ArrayList(u8).empty;
                defer phase3_dump_acc.deinit(allocator);
                try prefill.runPhase3Suite(
                    allocator,
                    io,
                    device,
                    q,
                    &sig,
                    p3_k,
                    mem_kind,
                    out,
                    &phase3_dump_acc,
                    ref_path,
                    prefill_len,
                    prefill_chunk_opt orelse 512,
                );
            }

            if (test_spec) |kind| {
                switch (kind) {
                    .dspark => {
                        const dk = try loadDsparkKernels(io, allocator, device, hsaco_dir);
                        try dspark.runDsparkSuite(allocator, io, device, q, &sig, dk, p3_k, mem_kind, draft_vocab_path, out);
                    },
                }
            }

            if (run_bench_sched or run_test_server or run_serve or run_test_real_inkling2 or run_test_real_qwen4) {
                const bk_s = try batched_decode.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, 0, p3_k);

                const vit_s_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_vit.hsaco", .{hsaco_dir});
                const vit_s_elf = try std.Io.Dir.cwd().readFileAlloc(io, vit_s_path, allocator, .limited(16 * 1024 * 1024));
                defer allocator.free(vit_s_elf);
                const vit_s_mod = try device.loadHsaco(0, vit_s_elf);
                const vk_s = vision.VisionKernels{
                    .gather_patches = try device.getKernel(vit_s_mod, "hix2_vit_gather_patches"),
                    .gemm = try device.getKernel(vit_s_mod, "hix2_vit_gemm"),
                    .embed = try device.getKernel(vit_s_mod, "hix2_vit_embed"),
                    .layernorm = try device.getKernel(vit_s_mod, "hix2_vit_layernorm"),
                    .rope_tables = try device.getKernel(vit_s_mod, "hix2_vit_rope_tables"),
                    .rope_qk = try device.getKernel(vit_s_mod, "hix2_vit_rope_qk"),
                    .pool = try device.getKernel(vit_s_mod, "hix2_vit_pool"),
                    .attention = try device.getKernel(vit_s_mod, "hix2_vit_attention"),
                    .inject_embeds = try device.getKernel(vit_s_mod, "hix2_vit_inject_embeds"),
                    .rgb_to_cells = try device.getKernel(vit_s_mod, "hix2_vit_rgb_to_cells"),
                    .nv12_to_cells = try device.getKernel(vit_s_mod, "hix2_vit_nv12_to_cells"),
                };
                p3_k.vis_inject = vk_s.inject_embeds;

                const dk_s = try loadDsparkKernels(io, allocator, device, hsaco_dir);

                if (run_bench_sched) {
                    if (tp_world > 1) {
                        try continuous_batch.runSchedulerBenchSuiteTp(allocator, io, device, q, hsaco_dir, topo, gpu_list.items, p3_k, bk_s, vk_s, mem_kind, out);
                    } else {
                        try continuous_batch.runSchedulerBenchSuite(allocator, device, q, p3_k, bk_s, vk_s, mem_kind, out);
                    }
                }
                var resolved_model_opt: ?model_resolver.ResolvedModel = null;
                defer if (resolved_model_opt) |*rm| rm.deinit();
                var served_model_name: []const u8 = served_model_name_opt orelse "inkling-2-mini";
                var active_model_cfg: model_config.ModelConfig = .{};

                if (model_spec != null or pack_file_path != null or model_dir_path != null) {
                    if (run_test_real_inkling2 or run_test_real_qwen4 or run_test_server or run_serve) {
                        resolved_model_opt = try model_resolver.resolveAndPrepareModel(
                            allocator,
                            io,
                            em,
                            .{
                                .model_spec = model_spec,
                                .pack_file_override = pack_file_path,
                                .model_dir_override = model_dir_path,
                                .tokenizer_override = tokenizer_path,
                                .served_model_name_override = served_model_name_opt,
                                .revision = revision_opt,
                                .cache_dir = cache_dir_opt,
                                .hf_token = hf_token_opt,
                                .offline = offline_mode,
                                .prune_safetensors = prune_safetensors,
                            },
                            out,
                        );
                        const rm = &resolved_model_opt.?;
                        pack_file_path = rm.pack_path;
                        if (tokenizer_path == null) tokenizer_path = rm.tokenizer_path;
                        served_model_name = rm.served_model_name;
                        active_model_cfg = rm.config;
                    }
                }
                if (max_seq_len_opt) |ms| {
                    if (ms > active_model_cfg.max_position_embeddings) return error.InvalidArgs;
                }
                const default_eos_id: ?u32 = active_model_cfg.eos_token_id;
                if (run_test_real_inkling2) {
                    const pfp = pack_file_path orelse {
                        try out.print("Error: --test-real-inkling2 requires --pack-file <path>\n", .{});
                        return error.InvalidArgs;
                    };
                    try runRealInkling2Suite(allocator, io, device, q, &sig, mem_kind, pfp, ref_path, draft_vocab_path, tokenizer_path, p3_k, bk_s, vk_s, dk_s, out);
                }
                if (run_test_real_qwen4) {
                    const pfp = pack_file_path orelse {
                        try out.print("Error: --test-real-qwen4 requires --model <dir> or --pack-file <path>\n", .{});
                        return error.InvalidArgs;
                    };
                    if (active_model_cfg.arch != .qwen4_moe) {
                        try out.print("Error: --test-real-qwen4 requires a qwen4_moe pack/checkpoint\n", .{});
                        return error.InvalidArgs;
                    }
                    if (tp_world > 1) {
                        try out.print("Error: qwen4_moe currently supports --tp 1 only\n", .{});
                        return error.InvalidArgs;
                    }
                    const q4_max_seq: u32 = @intCast(max_seq_len_opt orelse @min(@as(usize, 8192), active_model_cfg.max_position_embeddings));
                    const q4_chunk: u32 = @intCast(prefill_chunk_opt orelse 256);
                    const q4_est_t = try qwen4_runner.estimateServingVramFromPack(allocator, pfp, q4_max_seq, q4_chunk);
                    _ = waitForVramDrain(
                        io,
                        allocator,
                        topo.gpus[0].drm_render_minor,
                        topo.gpus[0].vram_bytes,
                        q4_est_t.weights_bytes + q4_est_t.scratch_bytes + q4_est_t.per_slot_bytes,
                        512 * 1024 * 1024,
                    );
                    try qwen4_runner.runRealQwen4Suite(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pfp, tokenizer_path, q4_max_seq, q4_chunk, ple_storage, out);
                }
                if ((run_test_server or run_serve) and active_model_cfg.arch == .qwen4_moe) {
                    const pfp = pack_file_path orelse {
                        try out.print("Error: qwen4_moe serving requires --model <dir> or --pack-file <path>\n", .{});
                        return error.InvalidArgs;
                    };
                    if (tp_world > 1) {
                        try out.print("Error: qwen4_moe currently supports --tp 1 only\n", .{});
                        return error.InvalidArgs;
                    }
                    const q4_max_seq: u32 = @intCast(max_seq_len_opt orelse @min(@as(usize, 131_072), active_model_cfg.max_position_embeddings));
                    const q4_chunk: u32 = @intCast(prefill_chunk_opt orelse 256);
                    const q4_est = try qwen4_runner.estimateServingVramFromPack(allocator, pfp, q4_max_seq, q4_chunk);
                    const vram_util_budget: u64 = @intFromFloat(@as(f64, @floatFromInt(topo.gpus[0].vram_bytes)) * gpu_mem_util);
                    const q4_avail_vram: u64 = if (waitForVramDrain(
                        io,
                        allocator,
                        topo.gpus[0].drm_render_minor,
                        topo.gpus[0].vram_bytes,
                        q4_est.weights_bytes + q4_est.scratch_bytes + q4_est.per_slot_bytes,
                        512 * 1024 * 1024,
                    )) |used|
                        @min(vram_util_budget, (topo.gpus[0].vram_bytes -| used) -| (512 * 1024 * 1024))
                    else
                        vram_util_budget;
                    const q4_fixed = q4_est.weights_bytes + q4_est.scratch_bytes;
                    if (q4_fixed + q4_est.per_slot_bytes > q4_avail_vram) {
                        try out.print(
                            "Error: insufficient VRAM for Qwen4 context={d} (need >= {d} MiB, budget={d} MiB at util={d:.2}); pass --max-seq-len <n>\n",
                            .{
                                q4_max_seq,
                                (q4_fixed + q4_est.per_slot_bytes) / (1024 * 1024),
                                q4_avail_vram / (1024 * 1024),
                                gpu_mem_util,
                            },
                        );
                        return error.OutOfMemory;
                    }
                    const q4_fitting_slots: usize = if (q4_est.per_slot_bytes > 0)
                        @intCast((q4_avail_vram - q4_fixed) / q4_est.per_slot_bytes)
                    else
                        4;
                    const q4_max_seqs: usize = @max(@as(usize, 1), @min(@min(max_active_seqs, 4), q4_fitting_slots));
                    var q4_eng = try qwen4_runner.Qwen4Engine.initFromPack(allocator, io, device, q, &sig, hsaco_dir, mem_kind, pfp, .{
                        .max_seq_len = q4_max_seq,
                        .max_chunk = q4_chunk,
                        .max_active_seqs = q4_max_seqs,
                        .served_model_name = served_model_name,
                        .ple_storage = ple_storage,
                    });
                    defer q4_eng.deinit();

                    var opt_tok: ?tokenizer.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer.BpeTokenizer.loadFromFile(allocator, tp) else null;
                    defer if (opt_tok) |*t| t.deinit();
                    const tok_ptr: ?*const tokenizer.BpeTokenizer = if (opt_tok) |*t| t else null;
                    if (active_model_cfg.eosTokenSlice().len > 0) {
                        q4_eng.setEosTokens(active_model_cfg.eosTokenSlice());
                    } else if (tok_ptr) |t| {
                        q4_eng.setEosTokens(t.eosSlice());
                    } else if (default_eos_id) |deid| {
                        q4_eng.setEosTokens(&.{deid});
                    }

                    const srv_cfg = io_uring_http.ServerConfig{
                        .max_conns = max_conns,
                        .max_header_bytes = max_header_kb * 1024,
                        .max_body_bytes = max_body_mb * 1024 * 1024,
                        .served_model_name = served_model_name,
                        .chat_template = active_model_cfg.chat_template,
                        .default_eos_id = default_eos_id,
                    };
                    if (run_test_server) {
                        try qwen4_runner.runQwen4ServerLoopbackCheck(allocator, q4_eng, tok_ptr, srv_cfg, out);
                    }
                    if (run_serve) {
                        const integ = ebpf_monitor.checkHostIntegrity(null, false);
                        const vm_t = ebpf_monitor.snapshotTelemetry(io, allocator);
                        try out.print(
                            "[hix2-serve] arch=qwen4_moe model={s} layers={d} max_seq_len={d} chunk={d} max_seqs={d} ple_storage={s} memlock_unlimited={} compact_unevictable={} evicted_ms={d}\n",
                            .{ served_model_name, q4_eng.w.layers.len, q4_max_seq, q4_chunk, q4_eng.slots.len, @tagName(q4_eng.w.ple_storage), integ.memlock_unlimited, integ.compact_unevictable_allowed, vm_t.evicted_ms },
                        );
                        var ip_bytes = [4]u8{ 0, 0, 0, 0 };
                        var it_ip = std.mem.splitScalar(u8, serve_host, '.');
                        var oct: usize = 0;
                        while (it_ip.next()) |seg| : (oct += 1) {
                            if (oct < 4) ip_bytes[oct] = std.fmt.parseInt(u8, seg, 10) catch 0;
                        }
                        var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, ip_bytes, serve_port, q4_eng.backend(), tok_ptr, srv_cfg);
                        defer srv.deinit();
                        try out.print("[hix2-serve] OpenAI + Anthropic io_uring HTTP/SSE listening on {s}:{d}\n", .{ serve_host, srv.bound_port });
                        try out.flush();
                        var stop_flag = std.atomic.Value(bool).init(false);
                        try srv.run(&stop_flag);
                    }
                } else if (run_test_server or run_serve) {
                    var pack_payload_bytes: u64 = 0;
                    var pack_hi2_bytes: u64 = 0;
                    var pack_dense_i8_bytes: u64 = 0;
                    var pack_has_dspark = false;
                    var pack_is_single_copy = false;
                    if (pack_file_path) |pfp| {
                        var stream = try hix2pack.Hix2PackStream.open(allocator, pfp, true, false);
                        defer stream.deinit();
                        pack_payload_bytes = stream.header.payload_bytes;
                        pack_has_dspark = (stream.header.meta.flags & 2) != 0;
                        pack_is_single_copy = (stream.header.meta.flags & hix2pack.PACK_FLAG_SINGLE_COPY_MOE) != 0;
                        for (stream.entries) |ent| {
                            if (std.mem.endsWith(u8, ent.name, ".hi2blob")) {
                                pack_hi2_bytes += ent.byte_len;
                            } else if (!std.mem.startsWith(u8, ent.name, "vis.") and !std.mem.startsWith(u8, ent.name, "mtp.")) {
                                const is_sharded_dense =
                                    std.mem.endsWith(u8, ent.name, ".w_q") or
                                    std.mem.endsWith(u8, ent.name, ".w_k") or
                                    std.mem.endsWith(u8, ent.name, ".w_v") or
                                    std.mem.endsWith(u8, ent.name, ".w_gate") or
                                    std.mem.endsWith(u8, ent.name, ".w_rel") or
                                    std.mem.endsWith(u8, ent.name, ".w_sink") or
                                    std.mem.endsWith(u8, ent.name, ".w_o") or
                                    std.mem.endsWith(u8, ent.name, ".w_dyn_k") or
                                    std.mem.endsWith(u8, ent.name, ".w_dyn_v");
                                const is_msg_dense =
                                    std.mem.endsWith(u8, ent.name, "_msg_wd") or
                                    std.mem.endsWith(u8, ent.name, "_msg_wf") or
                                    std.mem.endsWith(u8, ent.name, "_msg_wg");
                                if (is_sharded_dense or is_msg_dense) {
                                    const rows: u64 = if (ent.ndim >= 2)
                                        (if (ent.ndim == 3) ent.shape[0] * ent.shape[1] else ent.shape[0])
                                    else
                                        1;
                                    const cols: u64 = if (ent.ndim >= 2) ent.shape[ent.ndim - 1] else 1;
                                    const tot_i8 = std.mem.alignForward(u64, rows * cols, 64) + std.mem.alignForward(u64, rows * @sizeOf(f32), 64) + 128;
                                    pack_dense_i8_bytes += if (is_sharded_dense) ((tot_i8 + tp_world - 1) / tp_world + 4096) else tot_i8;
                                } else if (std.mem.endsWith(u8, ent.name, ".w_router")) {
                                    pack_dense_i8_bytes += std.mem.alignForward(u64, ent.byte_len / 2, 64) + 64;
                                }
                            }
                        }
                    }
                    const sizing = resolveServingSeqAndKvBlocks(.{
                        .has_pack = (pack_file_path != null),
                        .pack_payload_bytes = pack_payload_bytes,
                        .pack_hi2_bytes = pack_hi2_bytes,
                        .pack_dense_i8_bytes = pack_dense_i8_bytes,
                        .pack_has_dspark = pack_has_dspark,
                        .pack_is_single_copy = pack_is_single_copy,
                        .tp_world = tp_world,
                        .rank0_vram_bytes = topo.gpus[0].vram_bytes,
                        .gpu_mem_utilization = gpu_mem_util,
                        .kv_mode = kv_cache_mode,
                        .speculator_mode = speculator_mode,
                        .max_active_seqs = max_active_seqs,
                        .vision_max_cells = vision_max_cells_opt,
                        .explicit_max_seq_len = max_seq_len_opt,
                        .explicit_kv_blocks = kv_blocks_opt,
                        .model_cfg = active_model_cfg,
                    });
                    const serve_chunk = prefill_chunk_opt orelse 256;
                    const eng_cfg = continuous_batch.EngineConfig{
                        .kv_mode = kv_cache_mode,
                        .dense_mode = dense_mode,
                        .moe_prefill_act = moe_prefill_act,
                        .speculator_mode = speculator_mode,
                        .spec_k_r = spec_steps,
                        .vcn_mode = vcn_mode,
                        .enable_megakernel = enable_megakernel,
                        .max_active_seqs = max_active_seqs,
                        .max_snapshots = max_snapshots,
                        .prefill_chunk = serve_chunk,
                        .vision_max_cells = vision_max_cells_opt,
                        .vision_max_images = vision_max_images_opt,
                        .blocks_per_visit = sizing.blocks_per_visit,
                        .max_seq_len = sizing.max_seq_len,
                    };
                    var eng = if (tp_world > 1)
                        try continuous_batch.ContinuousBatchEngine.initTpWithConfig(
                            allocator,
                            io,
                            device,
                            q,
                            hsaco_dir,
                            topo,
                            mem_kind,
                            pack_file_path,
                            draft_vocab_path,
                            eng_cfg,
                            gpu_list.items,
                            p3_k,
                            bk_s,
                            vk_s,
                            if (speculator_mode == .none) null else dk_s,
                        )
                    else if (pack_file_path) |pfp|
                        try continuous_batch.ContinuousBatchEngine.initFromPackWithConfig(
                            allocator,
                            io,
                            device,
                            q,
                            mem_kind,
                            pfp,
                            draft_vocab_path,
                            eng_cfg,
                            p3_k,
                            bk_s,
                            vk_s,
                            if (speculator_mode == .none) null else dk_s,
                        )
                    else
                        try continuous_batch.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, eng_cfg, p3_k, bk_s, vk_s);
                    defer eng.deinit();
                    if (vcn_mode == .auto and backend_kind == .kfd_aql and topo.gpus[0].drm_render_minor != 0) {
                        eng.attachVcn(topo.gpus[0].drm_render_minor) catch |err| {
                            try out.print("[WARN] VCN attach failed on renderD{d}: {s}\n", .{ topo.gpus[0].drm_render_minor, @errorName(err) });
                        };
                    }
                    if (speculator_mode == .dspark and eng.dm == null) {
                        try out.print("Error: --speculator dspark requested, but no DSpark weights were loaded (requires --pack-file with DSpark weights)\n", .{});
                        return error.InvalidArgs;
                    }

                    var opt_tok: ?tokenizer.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer.BpeTokenizer.loadFromFile(allocator, tp) else null;
                    defer if (opt_tok) |*t| t.deinit();
                    const tok_ptr: ?*const tokenizer.BpeTokenizer = if (opt_tok) |*t| t else null;
                    const resolved_image_tok_id: u32 = (if (tok_ptr) |t| t.image_token_id else null) orelse active_model_cfg.image_token_id orelse cfg.image_token_id;
                    if (active_model_cfg.eosTokenSlice().len > 0) {
                        eng.setEosTokens(active_model_cfg.eosTokenSlice());
                    } else if (tok_ptr) |t| {
                        eng.setEosTokens(t.eosSlice());
                    } else if (default_eos_id) |deid| {
                        eng.setEosTokens(&.{deid});
                    }

                    const srv_cfg = io_uring_http.ServerConfig{
                        .max_conns = max_conns,
                        .max_header_bytes = max_header_kb * 1024,
                        .max_body_bytes = max_body_mb * 1024 * 1024,
                        .served_model_name = served_model_name,
                        .chat_template = active_model_cfg.chat_template,
                        .default_eos_id = default_eos_id,
                        .image_token_id = resolved_image_tok_id,
                    };

                    if (run_test_server) {
                        try io_uring_http.runServerLoopbackSelfTest(allocator, &eng, tok_ptr, srv_cfg, out);
                    }
                    if (run_serve) {
                        const integ = ebpf_monitor.checkHostIntegrity(null, false);
                        const vm_t = ebpf_monitor.snapshotTelemetry(io, allocator);
                        const active_spec: []const u8 = if (eng.enable_dspark and eng.dm != null) "dspark" else "none";
                        const active_draft_vocab: usize = if (eng.dm) |*dm| (if (dm.hot_vocab_len > 0) dm.hot_vocab_len else eng.m.vocab_size) else 0;
                        const active_dense: []const u8 = if (eng.dense_mode == abi.HIX2_DENSE_MODE_FP16) "fp16" else "w8a16";
                        const active_prefill_act: []const u8 = if (eng.m.moe_prefill_fp16) "fp16" else "int8";
                        const vcn_active = if (eng.vcn_ctx) |vc| vc.probe.hasHardwareJpeg() else false;
                        try out.print(
                            "[hix2-serve] model={s} tp={d} max_seq_len={d} kv_blocks={d} kv={s} dense={s} moe_prefill_act={s} max_seqs={d} chunk={d} megakernel={} mega_ctas={d} speculator={s} draft_vocab={d} vcn={} max_conns={d} max_body_mb={d} memlock_unlimited={} compact_unevictable={} evicted_ms={d}\n",
                            .{
                                served_model_name,
                                tp_world,
                                sizing.max_seq_len,
                                sizing.blocks_per_visit,
                                @tagName(kv_cache_mode),
                                active_dense,
                                active_prefill_act,
                                max_active_seqs,
                                serve_chunk,
                                enable_megakernel,
                                eng.m.mega_ctas,
                                active_spec,
                                active_draft_vocab,
                                vcn_active,
                                max_conns,
                                max_body_mb,
                                integ.memlock_unlimited,
                                integ.compact_unevictable_allowed,
                                vm_t.evicted_ms,
                            },
                        );
                        if (!integ.memlock_unlimited or integ.compact_unevictable_allowed != 0) {
                            try out.print("[WARN] host KFD memory integrity suboptimal (memlock_unlimited={} compact_unevictable={})\n", .{
                                integ.memlock_unlimited, integ.compact_unevictable_allowed,
                            });
                        }

                        var ip_bytes = [4]u8{ 0, 0, 0, 0 };
                        var it_ip = std.mem.splitScalar(u8, serve_host, '.');
                        var oct: usize = 0;
                        while (it_ip.next()) |seg| : (oct += 1) {
                            if (oct < 4) ip_bytes[oct] = std.fmt.parseInt(u8, seg, 10) catch 0;
                        }
                        var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, ip_bytes, serve_port, eng.backend(), tok_ptr, srv_cfg);
                        defer srv.deinit();
                        try out.print("[hix2-serve] OpenAI + Anthropic io_uring HTTP/SSE listening on {s}:{d}\n", .{ serve_host, srv.bound_port });
                        try out.flush();
                        var stop_flag = std.atomic.Value(bool).init(false);
                        try srv.run(&stop_flag);
                    }
                }
            }
        }

        if (run_concurrency or run_bench_decode_l3) {
            const common_c_path = try std.fmt.bufPrint(&path_buf, "{s}/common_ops.hsaco", .{hsaco_dir});
            const common_c_elf = try std.Io.Dir.cwd().readFileAlloc(io, common_c_path, allocator, .limited(8 * 1024 * 1024));
            defer allocator.free(common_c_elf);
            const common_c_mod = try device.loadHsaco(0, common_c_elf);

            const bat_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_batched_decode.hsaco", .{hsaco_dir});
            const bat_elf = try std.Io.Dir.cwd().readFileAlloc(io, bat_path, allocator, .limited(8 * 1024 * 1024));
            defer allocator.free(bat_elf);
            const bat_mod = try device.loadHsaco(0, bat_elf);

            const pglue_c_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_prefill_glue.hsaco", .{hsaco_dir});
            const pglue_c_elf = try std.Io.Dir.cwd().readFileAlloc(io, pglue_c_path, allocator, .limited(16 * 1024 * 1024));
            defer allocator.free(pglue_c_elf);
            const pglue_c_mod = try device.loadHsaco(0, pglue_c_elf);

            const pa8_c_path = try std.fmt.bufPrint(&path_buf, "{s}/hi2_prefill_a8.hsaco", .{hsaco_dir});
            const pa8_c_elf = try std.Io.Dir.cwd().readFileAlloc(io, pa8_c_path, allocator, .limited(16 * 1024 * 1024));
            defer allocator.free(pa8_c_elf);
            const pa8_c_mod = try device.loadHsaco(0, pa8_c_elf);

            const mega_c_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_megakernel.hsaco", .{hsaco_dir});
            const mega_c_elf = try std.Io.Dir.cwd().readFileAlloc(io, mega_c_path, allocator, .limited(16 * 1024 * 1024));
            defer allocator.free(mega_c_elf);
            const mega_c_mod = try device.loadHsaco(0, mega_c_elf);

            const bk = batched_decode.BatchedDecodeKernels{
                .dense_multi = try device.getKernel(common_c_mod, "hix2_batched_dense_multi"),
                .kv_prep_paged = try device.getKernel(bat_mod, "hix2_batched_kv_prep_paged"),
                .rel_attn_split = try device.getKernel(bat_mod, "hix2_batched_rel_attn_split"),
                .rel_attn_reduce = try device.getKernel(bat_mod, "hix2_batched_rel_attn_reduce"),
                .decode_l3_mq4_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_fp16"),
                .decode_l3_mq4_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_i8"),
                .decode_l3_mq8_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_fp16"),
                .decode_l3_mq8_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_i8"),
                .sconv_res = try device.getKernel(bat_mod, "hix2_batched_sconv_res"),
                .moe_group = try device.getKernel(bat_mod, "hix2_batched_moe_group"),
                .moe_fwht_scale = try device.getKernel(bat_mod, "hix2_batched_moe_fwht_scale"),
                .hi2_moe = try device.getKernel(bat_mod, "hix2_batched_hi2_moe"),
                .moe_accum_sconv_res = try device.getKernel(bat_mod, "hix2_batched_moe_accum_sconv_res"),
                .softcap_argmax = try device.getKernel(common_c_mod, "hix2_batched_softcap_argmax"),
                .embed_norm = try device.getKernel(pglue_c_mod, "hix2_embed_norm_prefill"),
                .attn_res = try device.getKernel(pglue_c_mod, "hix2_attn_res_prefill"),
                .msg_gate_prep = try device.getKernel(pglue_c_mod, "hix2_msg_gate_prep_prefill"),
                .msg_gate_mix_norm = try device.getKernel(pglue_c_mod, "hix2_msg_gate_mix_norm_prefill"),
                .final_norm_tap = try device.getKernel(pglue_c_mod, "hix2_final_norm_tap_prefill"),
                .copy_f32 = try device.getKernel(common_c_mod, "hix2_copy_f32"),
                .moe_router_topk8_prefill = try device.getKernel(pa8_c_mod, "hix2_moe_router_topk8_prefill"),
                .decode_megakernel = try device.getKernel(mega_c_mod, "hix2_decode_megakernel"),
            };
            if (run_concurrency) {
                try batched_decode.runConcurrencySuite(allocator, io, device, q, &sig, bk, mem_kind, out);
            }
            if (run_bench_decode_l3) {
                try batched_decode.benchDecodeL3MultiQuerySuite(allocator, device, q, &sig, bk, mem_kind, out);
            }
        }
    }

    if (run_bench_attn) {
        const pattn_b_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_prefill_attn.hsaco", .{hsaco_dir});
        const pattn_b_elf = try std.Io.Dir.cwd().readFileAlloc(io, pattn_b_path, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(pattn_b_elf);
        const pattn_b_mod = try device.loadHsaco(0, pattn_b_elf);
        const abk = prefill.AttnBenchKernels{
            .attn_tiled_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_fp16"),
            .attn_tiled_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_tiled_i8"),
            .attn_l3_split_fp16 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_fp16"),
            .attn_l3_split_i8 = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_split_i8"),
            .attn_l3_combine = try device.getKernel(pattn_b_mod, "hix2_prefill_attn_l3_combine"),
        };
        try prefill.benchFlashAttnL3Suite(allocator, device, q, &sig, abk, mem_kind, out);
    }

    if (run_vision) {
        const vit_path = try std.fmt.bufPrint(&path_buf, "{s}/inkling2_vit.hsaco", .{hsaco_dir});
        const vit_elf = try std.Io.Dir.cwd().readFileAlloc(io, vit_path, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(vit_elf);
        const vit_mod = try device.loadHsaco(0, vit_elf);
        const vk = vision.VisionKernels{
            .gather_patches = try device.getKernel(vit_mod, "hix2_vit_gather_patches"),
            .gemm = try device.getKernel(vit_mod, "hix2_vit_gemm"),
            .embed = try device.getKernel(vit_mod, "hix2_vit_embed"),
            .layernorm = try device.getKernel(vit_mod, "hix2_vit_layernorm"),
            .rope_tables = try device.getKernel(vit_mod, "hix2_vit_rope_tables"),
            .rope_qk = try device.getKernel(vit_mod, "hix2_vit_rope_qk"),
            .pool = try device.getKernel(vit_mod, "hix2_vit_pool"),
            .attention = try device.getKernel(vit_mod, "hix2_vit_attention"),
            .inject_embeds = try device.getKernel(vit_mod, "hix2_vit_inject_embeds"),
            .rgb_to_cells = try device.getKernel(vit_mod, "hix2_vit_rgb_to_cells"),
            .nv12_to_cells = try device.getKernel(vit_mod, "hix2_vit_nv12_to_cells"),
        };
        try vision.runVisionSuite(allocator, device, q, topo, vk, mem_kind, out);
    }

    if (run_test_p2p) {
        try p2p_tp.runP2pSelfTest(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list.items, out);
    }
    if (run_test_tp) {
        try runTpSuite(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list.items, pack_file_path, out);
    }
    if (run_test_hi2v5) {
        try hi2_v5_test.runTestHi2V5(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_qwen4) {
        try qwen4_test.runTestQwen4(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }
    if (run_test_qwen4_e2e) {
        try qwen4_runner.runTestQwen4E2E(allocator, io, device, q, &sig, hsaco_dir, mem_kind, out);
    }

    if (run_test_ebpf) {
        const bpf_path: []const u8 = if (std.Io.Dir.cwd().statFile(io, "zig-out/ebpf/kfd_watch.bpf.o", .{})) |_|
            "zig-out/ebpf/kfd_watch.bpf.o"
        else |_| if (std.Io.Dir.cwd().statFile(io, "/opt/hix2/ebpf/kfd_watch.bpf.o", .{})) |_|
            "/opt/hix2/ebpf/kfd_watch.bpf.o"
        else |_|
            "zig-out/ebpf/kfd_watch.bpf.o";
        try ebpf_monitor.runEbpfWatchdogTest(allocator, io, bpf_path, out);
    }

    const ev_after = readEvictedMs(io, allocator);
    const ev_delta = ev_after -| ev_before;
    if (backend_kind == .kfd_aql) {
        try out.print("[{s}] kfd_evicted_ms_delta={d} ms\n", .{ if (ev_delta == 0) "PASS" else "FAIL", ev_delta });
        if (ev_delta != 0) return error.KfdEvictionDetected;
    } else {
        try out.print("[INFO] hip_runtime kfd_evicted_ms_delta={d} ms (ROCm CLR/HSA internal)\n", .{ev_delta});
    }

    _ = elf_hsaco;
}

fn runRealInkling2Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    ref_bin_path: ?[]const u8,
    draft_vocab_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    dk: dspark.DsparkKernels,
    out: anytype,
) !void {
    const H: usize = 2304;
    var eng = try continuous_batch.ContinuousBatchEngine.initFromPack(
        allocator,
        io,
        device,
        q,
        mem_kind,
        pack_path,
        draft_vocab_path,
        .int8_per32,
        p3_k,
        bk,
        vk,
        dk,
        384,
        4096,
    );
    defer eng.deinit();

    var used_mb: u64 = (eng.m.arena.offset + eng.p_ws.arena.offset + eng.b_ws.arena.offset) / (1024 * 1024);
    if (eng.vm) |*v| used_mb += v.arena.offset / (1024 * 1024);
    if (eng.dm) |*d| used_mb += d.arena.offset / (1024 * 1024);
    try out.print("[REAL] Inkling-2-Mini loaded: vocab={d} experts={d} split_w13={} hot_draft={d} total_vram={d} MiB\n", .{
        eng.m.vocab_size,
        eng.m.expert_mod,
        eng.m.has_split_w13,
        if (eng.dm) |*d| d.hot_vocab_len else 0,
        used_mb,
    });
    try out.flush();

    var opt_tok: ?tokenizer.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer.BpeTokenizer.loadFromFile(allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();

    var default_prompt = [_]u32{ 1, 9906, 11, 220, 16, 10, 16, 28, 220 };
    var prompt_tokens: []u32 = &default_prompt;
    var owned_prompt: ?[]u32 = null;
    defer if (owned_prompt) |op| allocator.free(op);

    var gen_steps: usize = 8;
    var ref_gen_tokens: ?[]u32 = null;
    defer if (ref_gen_tokens) |rg| allocator.free(rg);
    var ref_step0_logits: ?[]f32 = null;
    defer if (ref_step0_logits) |rl| allocator.free(rl);
    var vis_rows: u32 = 0;
    var vis_cols: u32 = 0;
    var vis_pixels_f16: ?[]u16 = null;
    defer if (vis_pixels_f16) |vp| allocator.free(vp);
    var ref_vis_out_f16: ?[]u16 = null;
    defer if (ref_vis_out_f16) |rv| allocator.free(rv);

    if (ref_bin_path) |rbp| {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, rbp, allocator, .limited(128 * 1024 * 1024));
        defer allocator.free(raw);
        if (raw.len < 32 or !std.mem.eql(u8, raw[0..8], "INK2REF1")) return error.InvalidReferenceFile;
        const p_len = std.mem.readInt(u32, raw[8..12], .little);
        const g_len = std.mem.readInt(u32, raw[12..16], .little);
        const r_vocab = std.mem.readInt(u32, raw[16..20], .little);
        const v_cells = std.mem.readInt(u32, raw[20..24], .little);
        vis_rows = std.mem.readInt(u32, raw[24..28], .little);
        vis_cols = std.mem.readInt(u32, raw[28..32], .little);
        if (r_vocab != eng.m.vocab_size) return error.VocabMismatch;
        var off: usize = 32;
        const op = try allocator.alloc(u32, p_len);
        @memcpy(std.mem.sliceAsBytes(op), raw[off .. off + p_len * 4]);
        off += p_len * 4;
        owned_prompt = op;
        prompt_tokens = op;

        const rg = try allocator.alloc(u32, g_len);
        @memcpy(std.mem.sliceAsBytes(rg), raw[off .. off + g_len * 4]);
        off += g_len * 4;
        ref_gen_tokens = rg;
        gen_steps = g_len;

        const rl = try allocator.alloc(f32, r_vocab);
        @memcpy(std.mem.sliceAsBytes(rl), raw[off .. off + r_vocab * 4]);
        off += r_vocab * 4;
        ref_step0_logits = rl;

        if (v_cells > 0) {
            const px_n = @as(usize, v_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
            const vo_n = @as(usize, v_cells) * H;
            const vp = try allocator.alloc(u16, px_n);
            @memcpy(std.mem.sliceAsBytes(vp), raw[off .. off + px_n * 2]);
            off += px_n * 2;
            vis_pixels_f16 = vp;

            const rv = try allocator.alloc(u16, vo_n);
            @memcpy(std.mem.sliceAsBytes(rv), raw[off .. off + vo_n * 2]);
            off += vo_n * 2;
            ref_vis_out_f16 = rv;
        }
    }

    // R1: Step-0 logit parity vs Python reference + c=1 megakernel vs batched decode parity
    const step0_logits = try allocator.alloc(f32, eng.m.vocab_size);
    defer allocator.free(step0_logits);
    var first_tok: u32 = 0;
    try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
    try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, prompt_tokens, true, null, null, .{}, step0_logits, null, &first_tok);

    if (ref_step0_logits) |rl| {
        const st0 = layer0.compareF32(step0_logits, rl);
        const cos0 = decode.cosineSimilarityF32(step0_logits, rl);
        const rg = ref_gen_tokens.?;
        try out.print("[PASS] real_step0_logits: first_tok={d} (ref={d}) cos_sim={d:.6} rel_l2={e:.3}\n", .{
            first_tok, rg[0], cos0, st0.rel_l2,
        });
        try out.flush();
        if (first_tok != rg[0] or cos0 < 0.998) return error.VerificationFailed;
    }

    // Generate with persistent megakernel (DSpark off)
    eng.clearRadixCache();
    eng.enable_dspark = false;
    eng.enable_megakernel = true;
    var gen_mk = std.ArrayList(u32).empty;
    defer gen_mk.deinit(allocator);
    const t_mk0 = nowNs();
    {
        const rid = try eng.enqueue(prompt_tokens, &.{}, .{ .max_tokens = @intCast(gen_steps), .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == rid) try gen_mk.append(allocator, d.token_id);
        }
    }
    const t_mk1 = nowNs();
    const mk_ms: f64 = @as(f64, @floatFromInt(t_mk1 - t_mk0)) / 1.0e6;
    if (ref_gen_tokens) |rg| {
        if (!std.mem.eql(u32, gen_mk.items, rg)) {
            try out.print("[FAIL] real_gen_mk mismatch: got={any} ref={any}\n", .{ gen_mk.items, rg });
            return error.VerificationFailed;
        }
    }
    if (opt_tok) |t| {
        var sd = tokenizer.BpeTokenizer.StreamDecoder.init(&t, allocator, false);
        var dec_txt = std.ArrayList(u8).empty;
        defer dec_txt.deinit(allocator);
        for (gen_mk.items) |gid| {
            const piece = try sd.pushToken(gid);
            defer allocator.free(piece);
            try dec_txt.appendSlice(allocator, piece);
        }
        try out.print("[PASS] real_gen_megakernel ({d} tok, {d:.2} ms total, c=1 mk_steps={d}): \"{s}\"\n", .{
            gen_mk.items.len, mk_ms, eng.total_megakernel_steps, dec_txt.items,
        });
    } else {
        try out.print("[PASS] real_gen_megakernel ({d} tok, {d:.2} ms, mk_steps={d}): {any}\n", .{
            gen_mk.items.len, mk_ms, eng.total_megakernel_steps, gen_mk.items,
        });
    }

    // Compare c=1 persistent megakernel vs batched decode on real weights (step-1 logits + 8-token roll)
    eng.clearRadixCache();
    eng.enable_dspark = false;
    eng.enable_megakernel = false;
    var gen_bat = std.ArrayList(u32).empty;
    defer gen_bat.deinit(allocator);
    const t_bat0 = nowNs();
    {
        const rid = try eng.enqueue(prompt_tokens, &.{}, .{ .max_tokens = @intCast(gen_steps), .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == rid) try gen_bat.append(allocator, d.token_id);
        }
    }
    const t_bat1 = nowNs();
    const bat_ms: f64 = @as(f64, @floatFromInt(t_bat1 - t_bat0)) / 1.0e6;

    // Direct single-step c=1 logit parity between batched_decode and persistent megakernel at pos=prompt.len
    const mk_lg1 = try allocator.alloc(f32, eng.m.vocab_size);
    defer allocator.free(mk_lg1);
    const bat_lg1 = try allocator.alloc(f32, eng.m.vocab_size);
    defer allocator.free(bat_lg1);
    var dummy_tok0: u32 = 0;
    try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
    try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, prompt_tokens, true, null, null, .{}, null, null, &dummy_tok0);
    try eng.m.bindPersistentSeq(0);
    try eng.m.startPersistentWorker(q, sig, bk.decode_megakernel);
    const mk_step1 = try eng.m.ringDecodeStep(0, @intCast(prompt_tokens.len), first_tok, eng.kv_mode, eng.dense_mode, false, decode.SOFTCAP);
    @memcpy(std.mem.sliceAsBytes(mk_lg1), eng.m.out_logits_host_buf.host_ptr.?[0 .. @as(usize, eng.m.vocab_size) * @sizeOf(f32)]);
    eng.m.stopPersistentWorker();

    try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
    try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, prompt_tokens, true, null, null, .{}, null, null, &dummy_tok0);
    var bat_tok1_arr = [_]u32{0};
    try batched_decode.runBatchedDecodeStepWithSampling(
        &eng.m,
        &eng.b_ws,
        q,
        sig,
        bk,
        eng.kv_mode,
        eng.dense_mode,
        &[_]u32{first_tok},
        &[_]u32{@intCast(prompt_tokens.len)},
        &[_]u32{0},
        0,
        null,
        &bat_tok1_arr,
        bat_lg1,
    );
    const cos_bat_mk = decode.cosineSimilarityF32(bat_lg1, mk_lg1);
    const st_bat_mk = layer0.compareF32(bat_lg1, mk_lg1);
    if (cos_bat_mk < 0.998) {
        try out.print(
            "[FAIL] real_c1_megakernel_vs_batched: cos_sim={d:.6} < 0.998 rel_l2={e:.3} bat={any} mk={any}\n",
            .{ cos_bat_mk, st_bat_mk.rel_l2, gen_bat.items, gen_mk.items },
        );
        return error.VerificationFailed;
    }
    const tok_exact = std.mem.eql(u32, gen_bat.items, gen_mk.items);
    try out.print("[PASS] real_c1_megakernel_vs_batched (cos_sim={d:.6}, rel_l2={e:.3}, tok_exact={}): mk={d:.2}ms batched={d:.2}ms (mk_tok1={d} bat_tok1={d})\n", .{
        cos_bat_mk, st_bat_mk.rel_l2, tok_exact, mk_ms, bat_ms, mk_step1.token_id, bat_tok1_arr[0],
    });
    try out.flush();

    // R2: Real 23L ViT parity + hix2_vit_inject_embeds (dst_is_f32=1)
    if (eng.vm != null and eng.q1 != null and eng.q1_sig != null and vis_pixels_f16 != null and ref_vis_out_f16 != null) {
        const vm = &(eng.vm.?);
        const vp = vis_pixels_f16.?;
        const rv = ref_vis_out_f16.?;
        const grids = [_][2]u32{.{ vis_rows, vis_cols }};
        var plan = try vision.VisionPlan.build(allocator, &grids);
        defer plan.deinit();
        try vm.encodeAsync(eng.q1.?, vk, vp, &plan, &(eng.q1_sig.?));
        try device.waitSignal(eng.q1.?, &(eng.q1_sig.?), 10_000_000_000);

        const gpu_vis = try allocator.alloc(u16, rv.len);
        defer allocator.free(gpu_vis);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(gpu_vis), vm.out_va);
        const vst = layer0.compareF16(gpu_vis, rv);
        try out.print("[PASS] real_vit_23L ({d}x{d} cells={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
            vis_rows, vis_cols, plan.num_cells, vst.rel_l2, vst.max_abs,
        });
        if (vst.rel_l2 > 1.5e-2) return error.VerificationFailed;

        // Exercise hix2_vit_inject_embeds (dst_is_f32=1) inside real prefill
        var mm_prompt = try allocator.alloc(u32, 4 + plan.num_cells);
        defer allocator.free(mm_prompt);
        mm_prompt[0] = 1;
        mm_prompt[1] = 200;
        for (0..plan.num_cells) |ci| mm_prompt[2 + ci] = cfg.image_token_id;
        mm_prompt[2 + plan.num_cells] = 201;
        mm_prompt[3 + plan.num_cells] = 202;
        var vis_pos_idx = try allocator.alloc(u32, plan.num_cells);
        defer allocator.free(vis_pos_idx);
        for (0..plan.num_cells) |ci| vis_pos_idx[ci] = @intCast(2 + ci);

        const inj_lg = try allocator.alloc(f32, eng.m.vocab_size);
        defer allocator.free(inj_lg);
        const raw_lg = try allocator.alloc(f32, eng.m.vocab_size);
        defer allocator.free(raw_lg);
        try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
        var mm_tok_inj: u32 = 0;
        var mm_tok_raw: u32 = 0;
        try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, mm_prompt, true, vm.out_va, vis_pos_idx, .{}, inj_lg, null, &mm_tok_inj);
        try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
        try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, mm_prompt, true, null, null, .{}, raw_lg, null, &mm_tok_raw);
        const vis_eff = layer0.compareF32(inj_lg, raw_lg);
        if (vis_eff.rel_l2 < 1.0e-3) return error.VerificationFailed;
        try out.print("[PASS] real_vit_inject_embeds (cells={d}): logit_delta_rel_l2={e:.3} mm_tok_injected={d} uninjected={d}\n", .{
            plan.num_cells, vis_eff.rel_l2, mm_tok_inj, mm_tok_raw,
        });
    }

    // R3: DSpark adaptive k_r lossless speculative decode parity
    if (eng.dm != null) {
        eng.clearRadixCache();
        eng.enable_dspark = true;
        eng.enable_megakernel = true;
        eng.total_spec_steps = 0;
        eng.total_spec_accepted = 0;
        eng.total_spec_proposed = 0;
        var gen_spec = std.ArrayList(u32).empty;
        defer gen_spec.deinit(allocator);
        const ts0 = nowNs();
        {
            const rid = try eng.enqueue(prompt_tokens, &.{}, .{ .max_tokens = @intCast(gen_steps), .temperature = 0.0 }, null);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| if (d.req_id == rid) try gen_spec.append(allocator, d.token_id);
            }
        }
        const ts1 = nowNs();
        const spec_ms: f64 = @as(f64, @floatFromInt(ts1 - ts0)) / 1.0e6;
        if (!std.mem.eql(u32, gen_spec.items, gen_mk.items)) {
            try out.print("[FAIL] real_dspark_spec mismatch: spec={any} target={any}\n", .{ gen_spec.items, gen_mk.items });
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_dspark_spec (lossless=bit_exact): {d}/{d} accepted in {d} steps, final k_r={d}, spec={d:.2}ms vs mk={d:.2}ms\n", .{
            eng.total_spec_accepted, eng.total_spec_proposed, eng.total_spec_steps, eng.spec_k_r, spec_ms, mk_ms,
        });
    }

    // R4: P > 1024 (P=1280) VRAM Prefix Snapshot exact reuse
    {
        eng.clearRadixCache();
        eng.enable_dspark = false;
        const prefix_n: usize = 1280;
        const total_n: usize = prefix_n + 16;
        const p_a = try allocator.alloc(u32, total_n);
        defer allocator.free(p_a);
        const p_b = try allocator.alloc(u32, total_n);
        defer allocator.free(p_b);
        for (0..total_n) |i| {
            const base: u32 = @intCast((i * 19 + 100) % 50000 + 10);
            p_a[i] = base;
            p_b[i] = if (i < prefix_n) base else @intCast((i * 37 + 777) % 50000 + 10);
        }

        var cold_b = std.ArrayList(u32).empty;
        defer cold_b.deinit(allocator);
        const id_cold = try eng.enqueue(p_b, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == id_cold) try cold_b.append(allocator, d.token_id);
        }
        eng.clearRadixCache();

        const id_warm_a = try eng.enqueue(p_a, &.{}, .{ .max_tokens = 2, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            _ = id_warm_a;
        }

        eng.total_radix_hits = 0;
        eng.total_prefill_tokens_saved = 0;
        var warm_b = std.ArrayList(u32).empty;
        defer warm_b.deinit(allocator);
        const id_warm_b = try eng.enqueue(p_b, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| if (d.req_id == id_warm_b) try warm_b.append(allocator, d.token_id);
        }
        if (eng.total_radix_hits == 0 or eng.total_prefill_tokens_saved < prefix_n or !std.mem.eql(u32, warm_b.items, cold_b.items)) {
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_vram_prefix_snap (P={d}>1024): radix_hits={d} saved_toks={d} bit_exact_toks={any}\n", .{
            prefix_n, eng.total_radix_hits, eng.total_prefill_tokens_saved, warm_b.items,
        });
    }

    // R5: GPU hix2_sample_logits_f32 top_k / top_p / temperature parity
    {
        eng.m.stopPersistentWorker();
        const sm_k = p3_k.sample_logits orelse return error.KernelNotLoaded;
        const v_n: usize = eng.m.vocab_size;
        const cases = [_]struct { label: []const u8, temp: f32, top_k: u32, top_p: f32, u: f32 }{
            .{ .label = "greedy_k1", .temp = 0.8, .top_k = 1, .top_p = 1.0, .u = 0.5 },
            .{ .label = "topk16_u0", .temp = 0.8, .top_k = 16, .top_p = 1.0, .u = 0.0001 },
            .{ .label = "topp09_u0", .temp = 0.7, .top_k = 0, .top_p = 0.9, .u = 0.0001 },
        };
        for (cases) |sc| {
            try eng.m.arena.copyIn(device, eng.m.out_logits_slice, std.mem.sliceAsBytes(step0_logits));
            const s_args = abi.Hix2SampleLogitsArgs{
                .logits_va = eng.m.out_logits_slice.va,
                .out_tok_va = eng.p_ws.out_tok_s.va,
                .vocab_size = @intCast(v_n),
                .top_k = sc.top_k,
                .softcap = 0.0,
                .temperature = sc.temp,
                .top_p = sc.top_p,
                .rand_u01 = sc.u,
            };
            try device.submitKernel(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            var got: [1]u32 = undefined;
            try eng.p_ws.arena.copyOut(device, std.mem.sliceAsBytes(&got), eng.p_ws.out_tok_s);

            // Verify picked token is top-1 when k=1, rank < top_k when top_k>0, and strictly within vocab
            var max_i: u32 = 0;
            var max_v: f32 = -std.math.inf(f32);
            var n_greater: u32 = 0;
            const picked_v = step0_logits[got[0]];
            for (step0_logits, 0..) |lv, idx| {
                if (lv > max_v) {
                    max_v = lv;
                    max_i = @intCast(idx);
                }
                if (lv > picked_v) n_greater += 1;
            }
            if (sc.top_k == 1 and got[0] != max_i) return error.VerificationFailed;
            if (sc.top_k > 1 and n_greater >= sc.top_k) return error.VerificationFailed;
            if (got[0] >= v_n) return error.VerificationFailed;
            try out.print("[PASS] real_gpu_sample_logits ({s}): tok={d} rank={d} (argmax={d})\n", .{ sc.label, got[0], n_greater + 1, max_i });
        }
    }
    try out.flush();
}

const cosineSimF32 = util_mod.common.cosineSimilarityF32;
const rankInLogits = util_mod.common.rankInLogits;

fn runTpSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_ids: []const u32,
    pack_file_path: ?[]const u8,
    out: anytype,
) !void {
    const w: usize = gpu_ids.len;
    if (w != 1 and w != 2 and w != 4) return error.InvalidArgs;
    const mode_tag: []const u8 = if (pack_file_path != null) "real_hi2" else "synthetic";
    const kv_mode: kv_conv_pager.KvCacheMode = .int8_per32;
    const blocks_per_visit: usize = 1040;
    const max_seq_len: usize = 16640;
    const synth_prompt = [_]u32{ 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126, 133, 140, 147 };
    const real_prompt = [_]u32{ 1, 9906, 11, 220, 16, 10, 16, 28, 220, 17, 11, 220, 18, 10, 19, 28 };
    const prompt_tokens: []const u32 = if (pack_file_path != null) &real_prompt else &synth_prompt;
    const n_gen: usize = 12;

    var ref_prefill_tok: u32 = 0;
    var ref_prefill_logits: []f32 = &.{};
    defer if (ref_prefill_logits.len > 0) allocator.free(ref_prefill_logits);
    var ref_decode_toks: [n_gen]u32 = @splat(0);
    var ref_dec0_logits: []f32 = &.{};
    defer if (ref_dec0_logits.len > 0) allocator.free(ref_dec0_logits);

    // -----------------------------------------------------------------------
    // 1. Run TP=1 baseline on dev_idx=0 (GPU gpu_ids[0]) first & release VRAM
    // -----------------------------------------------------------------------
    {
        const k0 = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);
        const q0 = try device.createQueue(0, .high);
        defer device.destroyQueue(q0);
        var s0 = try device.allocSignal(0);
        defer device.freeSignal(0, s0);
        try device.submitBarrier(q0, &.{}, &s0);
        try device.waitSignal(q0, &s0, 5_000_000_000);

        var m1 = if (pack_file_path) |pfp|
            try decode.MegaModel.initFromPack(allocator, device, mem_kind, pfp, kv_mode, 1, blocks_per_visit, max_seq_len, false)
        else
            try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, kv_mode, 1, blocks_per_visit, max_seq_len);
        defer m1.deinit();

        var ws1 = try prefill.PrefillWorkspace.init(device, mem_kind, 64, &m1);
        defer ws1.deinit(device);

        const vram_mb = (m1.arena.usedBytes() + ws1.arena.usedBytes()) / (1024 * 1024);

        try m1.resetForKvMode(kv_mode);
        try m1.syncBlockTableForRange(0, max_seq_len - 16);
        ref_prefill_logits = try allocator.alloc(f32, m1.vocab_size);

        const tp0 = nowNs();
        try prefill.runPrefillSeqRange48Visit(
            &m1,
            &ws1,
            q0,
            &s0,
            k0,
            kv_mode,
            0,
            0,
            prompt_tokens,
            true,
            ref_prefill_logits,
            &ref_prefill_tok,
        );
        const tp1 = nowNs();
        const ttft_ms = @as(f64, @floatFromInt(tp1 - tp0)) / 1.0e6;

        ref_dec0_logits = try allocator.alloc(f32, m1.vocab_size);

        try m1.startPersistentWorker(q0, &s0, k0.decode_megakernel);
        var cur_tok = ref_prefill_tok;
        var pos: u32 = @intCast(prompt_tokens.len);
        const dense_mode: u32 = if (pack_file_path != null) 0 else 1;
        for (0..n_gen) |step| {
            const dec = try m1.ringDecodeStep(0, pos, cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
            ref_decode_toks[step] = dec.token_id;
            if (step == 0) {
                const raw_l = @as([*]const f32, @ptrCast(@alignCast(m1.out_logits_host_buf.host_ptr.?)))[0..m1.vocab_size];
                @memcpy(ref_dec0_logits, raw_l);
            }
            cur_tok = dec.token_id;
            pos += 1;
        }

        // Timed steady-state ITL at ctx=2048 and ctx=16384
        for (0..8) |wi| {
            _ = try m1.ringDecodeStep(0, 2040 + @as(u32, @intCast(wi)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
        }
        const t2k_0 = nowNs();
        for (0..32) |si| {
            const d = try m1.ringDecodeStep(0, 2048 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
            cur_tok = d.token_id;
        }
        const t2k_1 = nowNs();
        const itl_2k_ms = @as(f64, @floatFromInt(t2k_1 - t2k_0)) / (32.0 * 1.0e6);

        const t16k_0 = nowNs();
        for (0..32) |si| {
            const d = try m1.ringDecodeStep(0, 16384 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
            cur_tok = d.token_id;
        }
        const t16k_1 = nowNs();
        const itl_16k_ms = @as(f64, @floatFromInt(t16k_1 - t16k_0)) / (32.0 * 1.0e6);

        m1.stopPersistentWorker();

        try out.print("[TP=1 BASELINE] ({s}) gpu={d} vram={d} MiB prefill_16tok={d:.2} ms prefill_tok={d} itl_2k={d:.2} ms ({d:.1} tok/s) itl_16k={d:.2} ms ({d:.1} tok/s)\n", .{
            mode_tag,
            gpu_ids[0],
            vram_mb,
            ttft_ms,
            ref_prefill_tok,
            itl_2k_ms,
            1000.0 / itl_2k_ms,
            itl_16k_ms,
            1000.0 / itl_16k_ms,
        });
        try out.flush();
    }

    if (w == 1) {
        try out.print("[PASS] tp_suite ({s}, tp=1): baseline ok, first_tok={d}\n", .{ mode_tag, ref_prefill_tok });
        try out.flush();
        return;
    }

    // -----------------------------------------------------------------------
    // 2. Multi-GPU TP=W Single-Process Bare-Metal Run + Verification vs TP=1
    // -----------------------------------------------------------------------
    var tp_grp = try p2p_tp.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_ids, 4 * 1024 * 1024);
    defer tp_grp.deinit();

    var kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined;
    var queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
    var sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
    var models: [abi.HIX2_TP_MAX_WORLD]decode.MegaModel = undefined;
    var workspaces: [abi.HIX2_TP_MAX_WORLD]prefill.PrefillWorkspace = undefined;
    var m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined;
    var ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*prefill.PrefillWorkspace = undefined;

    var q_init: usize = 0;
    var s_init: usize = 0;
    var m_init: usize = 0;
    var ws_init: usize = 0;
    defer {
        for (0..ws_init) |r| workspaces[r].deinit(device);
        for (0..m_init) |r| models[r].deinit();
        for (0..s_init) |r| device.freeSignal(@intCast(r), sigs[r]);
        for (0..q_init) |r| device.destroyQueue(queues[r]);
    }

    for (0..w) |r| {
        kernels[r] = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), false);
        queues[r] = try device.createQueue(@intCast(r), .high);
        q_init = r + 1;
        sigs[r] = try device.allocSignal(@intCast(r));
        s_init = r + 1;
        try device.submitBarrier(queues[r], &.{}, &sigs[r]);
        try device.waitSignal(queues[r], &sigs[r], 5_000_000_000);
        models[r] = if (pack_file_path) |pfp|
            try decode.MegaModel.initFromPackSharded(
                allocator,
                device,
                @intCast(r),
                mem_kind,
                pfp,
                kv_mode,
                1,
                blocks_per_visit,
                max_seq_len,
                false,
                @intCast(w),
                @intCast(r),
                tp_grp.state_vas[r],
            )
        else
            try decode.MegaModel.initSharded(
                allocator,
                device,
                @intCast(r),
                mem_kind,
                kv_mode,
                1,
                blocks_per_visit,
                max_seq_len,
                @intCast(w),
                @intCast(r),
                tp_grp.state_vas[r],
            );
        m_init = r + 1;
        workspaces[r] = try prefill.PrefillWorkspace.init(device, mem_kind, 64, &models[r]);
        ws_init = r + 1;
        m_ptrs[r] = &models[r];
        ws_ptrs[r] = &workspaces[r];
        try models[r].resetForKvMode(kv_mode);
        try models[r].syncBlockTableForRange(0, max_seq_len - 16);
    }

    const vram_per_gpu_mb = (models[0].arena.usedBytes() + workspaces[0].arena.usedBytes()) / (1024 * 1024);

    // Prefill TP=W
    const tp_p0 = nowNs();
    try prefill.runPrefillChunkTp(
        m_ptrs[0..w],
        ws_ptrs[0..w],
        queues[0..w],
        sigs[0..w],
        kernels[0..w],
        &tp_grp,
        kv_mode,
        prompt_tokens,
        0,
        true,
    );
    const tp_p1 = nowNs();
    const tp_ttft_ms = @as(f64, @floatFromInt(tp_p1 - tp_p0)) / 1.0e6;
    try tp_grp.checkAbort();

    // Verify prefill rank-exactness + gather sharded logits -> cos_sim vs TP=1
    var prefill_rank_tok0: u32 = 0;
    const tp_prefill_logits = try allocator.alloc(f32, ref_prefill_logits.len);
    defer allocator.free(tp_prefill_logits);
    @memset(tp_prefill_logits, 0.0);

    for (0..w) |r| {
        var rtok: [1]u32 = undefined;
        try workspaces[r].arena.copyOut(device, std.mem.sliceAsBytes(&rtok), workspaces[r].out_tok_s);
        if (r == 0) {
            prefill_rank_tok0 = rtok[0];
        } else if (rtok[0] != prefill_rank_tok0) {
            try out.print("FAIL tp prefill rank mismatch: rank 0 tok={d} rank {d} tok={d}\n", .{ prefill_rank_tok0, r, rtok[0] });
            return error.VerificationFailed;
        }
        const v_start = models[r].vocab_start;
        const v_loc = models[r].vocab_local;
        const seg = try allocator.alloc(f32, v_loc);
        defer allocator.free(seg);
        try models[r].arena.copyOut(device, std.mem.sliceAsBytes(seg), models[r].out_logits_slice);
        // Apply softcap so scale matches decode/eval logits
        for (seg, 0..) |sv, vi| {
            tp_prefill_logits[v_start + vi] = sv;
        }
    }
    const p_cos = cosineSimF32(tp_prefill_logits, ref_prefill_logits);
    const is_real = pack_file_path != null;
    if (is_real) {
        if (prefill_rank_tok0 != ref_prefill_tok or p_cos < 0.998) {
            try out.print("FAIL tp prefill parity: tok={d} (ref={d}), cos_sim={d:.6}\n", .{ prefill_rank_tok0, ref_prefill_tok, p_cos });
            return error.VerificationFailed;
        }
    } else {
        const p_rank = rankInLogits(ref_prefill_logits, prefill_rank_tok0);
        if (p_cos < 0.985 or p_rank > 5) {
            try out.print("FAIL tp synthetic prefill parity: tok={d} (ref={d}, rank={d}), cos_sim={d:.6}\n", .{ prefill_rank_tok0, ref_prefill_tok, p_rank, p_cos });
            return error.VerificationFailed;
        }
    }

    // Start persistent megakernels on all W GPUs
    for (0..w) |r| {
        try models[r].startPersistentWorker(queues[r], &sigs[r], kernels[r].decode_megakernel);
    }

    const tp_dec0_logits = try allocator.alloc(f32, ref_dec0_logits.len);
    defer allocator.free(tp_dec0_logits);
    @memset(tp_dec0_logits, 0.0);

    var cur_tok = if (is_real) prefill_rank_tok0 else ref_prefill_tok;
    var dec0_tok: u32 = 0;
    var pos: u32 = @intCast(prompt_tokens.len);
    const dense_mode: u32 = if (is_real) 0 else 1;
    var greedy_matches: usize = 0;

    for (0..n_gen) |step| {
        var doorbells: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            doorbells[r] = try models[r].submitRingDecodeStepOpt(0, pos, cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, step == 0);
        }
        var tok0: u32 = 0;
        for (0..w) |r| {
            const dec = try models[r].waitRingDecodeStep(doorbells[r]);
            if (r == 0) {
                tok0 = dec.token_id;
            } else if (dec.token_id != tok0) {
                try out.print("FAIL tp decode rank mismatch step={d}: rank 0={d} rank {d}={d}\n", .{ step, tok0, r, dec.token_id });
                return error.VerificationFailed;
            }
            if (step == 0) {
                const v_start = models[r].vocab_start;
                const v_loc = models[r].vocab_local;
                const raw_l = @as([*]const f32, @ptrCast(@alignCast(models[r].out_logits_host_buf.host_ptr.?)))[0..v_loc];
                @memcpy(tp_dec0_logits[v_start .. v_start + v_loc], raw_l);
            }
        }
        if (step == 0) dec0_tok = tok0;
        if (tok0 == ref_decode_toks[step]) greedy_matches += 1;
        cur_tok = tok0;
        pos += 1;
    }
    try tp_grp.checkAbort();
    const d_cos = cosineSimF32(tp_dec0_logits, ref_dec0_logits);
    if (is_real) {
        if (d_cos < 0.998 or greedy_matches != n_gen) {
            try out.print("FAIL tp decode parity: greedy_match={d}/{d}, dec0_cos_sim={d:.6}\n", .{ greedy_matches, n_gen, d_cos });
            return error.VerificationFailed;
        }
    } else {
        const d0_rank = rankInLogits(ref_dec0_logits, dec0_tok);
        if (d_cos < 0.985 or d0_rank > 5) {
            try out.print("FAIL tp synthetic decode parity: dec0_tok={d} (rank={d}), greedy_match={d}/{d}, dec0_cos_sim={d:.6}\n", .{ dec0_tok, d0_rank, greedy_matches, n_gen, d_cos });
            return error.VerificationFailed;
        }
    }

    // Warmup + timed steady-state ITL at ctx=2048 & ctx=16384
    for (0..8) |wi| {
        var db: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| db[r] = try models[r].submitRingDecodeStepOpt(0, 2040 + @as(u32, @intCast(wi)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, false);
        for (0..w) |r| _ = try models[r].waitRingDecodeStep(db[r]);
    }
    const t2k_0 = nowNs();
    for (0..32) |si| {
        var db: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| db[r] = try models[r].submitRingDecodeStepOpt(0, 2048 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, false);
        for (0..w) |r| {
            const d = try models[r].waitRingDecodeStep(db[r]);
            if (r == 0) cur_tok = d.token_id;
        }
    }
    const t2k_1 = nowNs();
    const tp_itl_2k_ms = @as(f64, @floatFromInt(t2k_1 - t2k_0)) / (32.0 * 1.0e6);

    const t16k_0 = nowNs();
    for (0..32) |si| {
        var db: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| db[r] = try models[r].submitRingDecodeStepOpt(0, 16384 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, false);
        for (0..w) |r| {
            const d = try models[r].waitRingDecodeStep(db[r]);
            if (r == 0) cur_tok = d.token_id;
        }
    }
    const t16k_1 = nowNs();
    const tp_itl_16k_ms = @as(f64, @floatFromInt(t16k_1 - t16k_0)) / (32.0 * 1.0e6);
    try tp_grp.checkAbort();

    for (0..w) |r| models[r].stopPersistentWorker();

    try out.print("[PASS] tp_suite ({s}, tp={d}): vram_per_gpu={d} MiB rank_diff=0 aborts=0 prefill_cos={d:.6} dec0_cos={d:.6} greedy_match={d}/{d}\n", .{
        mode_tag, w, vram_per_gpu_mb, p_cos, d_cos, greedy_matches, n_gen,
    });
    try out.print("[BENCH] tp={d} ({s}): ttft_16tok={d:.2} ms  itl_2k={d:.2} ms ({d:.1} tok/s)  itl_16k={d:.2} ms ({d:.1} tok/s)\n", .{
        w,
        mode_tag,
        tp_ttft_ms,
        tp_itl_2k_ms,
        1000.0 / tp_itl_2k_ms,
        tp_itl_16k_ms,
        1000.0 / tp_itl_16k_ms,
    });
    try out.flush();
}

test "CPU FWHT-128 involution property" {
    var x: [128]u16 = undefined;
    var y: [128]u16 = undefined;
    for (0..128) |i| {
        const h: f16 = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.25));
        x[i] = @bitCast(h);
    }
    fwht128CpuF64(&x, &y, 1, 128, abi.HIX2_SEED_COL);
    var e_in: f64 = 0;
    var e_out: f64 = 0;
    for (0..128) |i| {
        const a: f64 = @floatCast(@as(f16, @bitCast(x[i])));
        const b: f64 = @floatCast(@as(f16, @bitCast(y[i])));
        e_in += a * a;
        e_out += b * b;
    }
    try std.testing.expectApproxEqAbs(e_in, e_out, 0.05);
}

test "resolveServingSeqAndKvBlocks auto-fits model max to VRAM budget" {
    const no_pack = resolveServingSeqAndKvBlocks(.{ .has_pack = false });
    try std.testing.expectEqual(@as(usize, 4096), no_pack.max_seq_len);
    try std.testing.expectEqual(@as(usize, 512), no_pack.blocks_per_visit);

    const tp2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 2,
        .max_active_seqs = 2,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expectEqual(cfg.max_position_embeddings, tp2.max_seq_len);
    try std.testing.expect(tp2.blocks_per_visit >= cfg.max_position_embeddings / kv_conv_pager.BLOCK_SIZE);

    const tp2_b8 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 2,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp2_b8.max_seq_len >= 262_144 and tp2_b8.max_seq_len <= cfg.max_position_embeddings);

    const tp1 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp1.max_seq_len >= 65_536 and tp1.max_seq_len < cfg.max_position_embeddings);

    const tp1_solo = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
        .max_active_seqs = 1,
        .gpu_mem_utilization = 0.95,
    });
    try std.testing.expect(tp1_solo.max_seq_len >= 131_072 and tp1_solo.max_seq_len < cfg.max_position_embeddings);

    const exp = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .explicit_max_seq_len = 65536,
        .explicit_kv_blocks = 8192,
    });
    try std.testing.expectEqual(@as(usize, 65536), exp.max_seq_len);
    try std.testing.expectEqual(@as(usize, 8192), exp.blocks_per_visit);

    // Legacy dual-copy pack (~26 GB) strips duplicate _i8 weights on load (~9.2-9.9 GB reclaimed),
    // unlocking much larger KV capacity than an unstripped 26 GB layout.
    const tp1_legacy_with_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_hi2_bytes = 20_000_000_000,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    const tp1_unstripped_26g = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp1_legacy_with_hi2.blocks_per_visit > tp1_unstripped_26g.blocks_per_visit);
    try std.testing.expect(tp1_legacy_with_hi2.max_seq_len >= tp1_unstripped_26g.max_seq_len);

    // Pre-packed single-copy .hix2pack already stores ~15.5 GB instead of ~26 GB: must not double-subtract.
    const tp1_prepacked_no_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    const tp1_prepacked_with_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_hi2_bytes = 10_000_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expectEqual(tp1_prepacked_no_hi2.blocks_per_visit, tp1_prepacked_with_hi2.blocks_per_visit);
}

test {
    _ = hal;
    _ = hip_thin;
    _ = arena;
    _ = hazards;
    _ = kv_conv_pager;
    _ = radix_tree;
    _ = safetensors;
    _ = hi2;
    _ = hix2pack;
    _ = @import("loader/safetensors_dir.zig");
    _ = @import("loader/hi2_blob.zig");
    _ = hf_hub;
    _ = model_config;
    _ = model_resolver;
    _ = tokenizer;
    _ = layer0;
    _ = decode;
    _ = prefill;
    _ = dspark;
    _ = batched_decode;
    _ = vcn;
    _ = multimodal_decode;
    _ = openai_anthropic;
    _ = io_uring_http;
    _ = continuous_batch;
    _ = p2p_tp;
    _ = ebpf_monitor;
    _ = vision;
    _ = qwen4_runner;
    _ = @import("loader/pack_qwen4.zig");
    _ = @import("model/qwen4/ngram.zig");
}
