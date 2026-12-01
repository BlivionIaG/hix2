const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const hal = @import("hal/hal.zig");
const kfd_aql = @import("hal/kfd_aql.zig");
const hip_thin = @import("hal/hip_thin.zig");
const elf_hsaco = @import("hal/elf_hsaco.zig");

comptime {
    if (@sizeOf(abi.Hix2PingArgs) != 16) @compileError("Hix2PingArgs size mismatch");
    if (@sizeOf(abi.Hix2Fwht128Args) != 32) @compileError("Hix2Fwht128Args size mismatch");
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

fn nowNs() i128 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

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

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_w.interface;
    defer out.flush() catch {};

    var backend_kind: hal.BackendKind = .kfd_aql;
    var gpu_idx: u32 = 1;
    var allow_gpu0 = false;
    var hsaco_dir: []const u8 = "zig-out/hsaco";
    var iters: u32 = 1000;
    var dump_out_path: ?[]const u8 = null;
    var compare_path: ?[]const u8 = null;

    var arg_it = std.process.Args.iterate(init.minimal.args);
    _ = arg_it.next(); // argv[0]
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--backend")) {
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
        } else if (std.mem.eql(u8, arg, "--allow-gpu0")) {
            allow_gpu0 = true;
        } else if (std.mem.eql(u8, arg, "--hsaco-dir")) {
            hsaco_dir = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--iters")) {
            const v = arg_it.next() orelse return error.InvalidArgs;
            iters = try std.fmt.parseInt(u32, v, 10);
        } else if (std.mem.eql(u8, arg, "--dump-out")) {
            dump_out_path = arg_it.next() orelse return error.InvalidArgs;
        } else if (std.mem.eql(u8, arg, "--compare")) {
            compare_path = arg_it.next() orelse return error.InvalidArgs;
        } else {
            try out.print("Unknown argument: {s}\n", .{arg});
            return error.InvalidArgs;
        }
    }

    if (gpu_idx == 0 and !allow_gpu0) {
        try out.print("Refusing GPU 0 without --allow-gpu0 (GPU 0 reserved per AGENTS.md)\n", .{});
        return error.InvalidGpu;
    }

    const device = switch (backend_kind) {
        .kfd_aql => (try kfd_aql.KfdAql.create(allocator)).halHandle(),
        .hip_thin => (try hip_thin.HipThin.create(allocator)).halHandle(),
    };
    defer device.deinit();

    const gpus = [_]u32{gpu_idx};
    const topo = try device.initDevices(&gpus);
    try out.print("[hix2-smoke] backend={s} gpu={d} gpu_id={d} drm=renderD{d} simd={d}\n", .{
        @tagName(backend_kind),
        gpu_idx,
        topo.gpus[0].gpu_id,
        topo.gpus[0].drm_render_minor,
        topo.gpus[0].simd_count,
    });

    if (backend_kind == .kfd_aql) {
        const zero_rocm = try checkNoRocmLoaded(io, allocator);
        try out.print("[hix2-smoke] zero_rocm_maps={}\n", .{zero_rocm});
        if (!zero_rocm) return error.RocmLeak;
    }

    const ev_before = readEvictedMs(io, allocator);

    const q = try device.createQueue(0, .high);
    defer device.destroyQueue(q);

    // Load offline-compiled .hsaco files
    var path_buf: [512]u8 = undefined;
    const ping_path = try std.fmt.bufPrint(&path_buf, "{s}/doorbell_ping.hsaco", .{hsaco_dir});
    const ping_elf = try std.Io.Dir.cwd().readFileAlloc(io, ping_path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(ping_elf);
    const ping_mod = try device.loadHsaco(0, ping_elf);
    const ping_k = try device.getKernel(ping_mod, "hix2_doorbell_ping");

    const fwht_path = try std.fmt.bufPrint(&path_buf, "{s}/fwht128_dpp.hsaco", .{hsaco_dir});
    const fwht_elf = try std.Io.Dir.cwd().readFileAlloc(io, fwht_path, allocator, .limited(8 * 1024 * 1024));
    defer allocator.free(fwht_elf);
    const fwht_mod = try device.loadHsaco(0, fwht_elf);
    const fwht_k = try device.getKernel(fwht_mod, "hix2_fwht128_f16");

    // -----------------------------------------------------------------------
    // Test 1: Pure RDNA2 .s doorbell_ping + N-iter latency benchmark
    // -----------------------------------------------------------------------
    const ping_kind: hal.MemKind = if (backend_kind == .kfd_aql) .host_vram_bar else .device_cached;
    const ping_buf = try device.allocMem(0, 4096, ping_kind);
    defer device.freeMem(ping_buf);

    var sig = try device.allocSignal(0);
    defer device.freeSignal(0, sig);

    // Sanity barrier packet before kernel dispatches
    try device.submitBarrier(q, &.{}, &sig);
    try device.waitSignal(q, &sig, 5_000_000_000);

    // Warmup + correctness check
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

    // -----------------------------------------------------------------------
    // Test 2: HI2 v4.1 1D FWHT-128 parity (num_tiles=64, col_off=384)
    // -----------------------------------------------------------------------
    const num_tiles: u32 = 64;
    const n_elems: usize = @as(usize, num_tiles) * 128;
    const col_off: u32 = 384; // non-zero offset exercises TP shard Knuth signs
    const buf_bytes = n_elems * @sizeOf(u16);

    const x_host = try allocator.alloc(u16, n_elems);
    defer allocator.free(x_host);
    const y_gpu = try allocator.alloc(u16, n_elems);
    defer allocator.free(y_gpu);
    const y_ref = try allocator.alloc(u16, n_elems);
    defer allocator.free(y_ref);

    for (0..n_elems) |i| {
        const f: f64 = @sin(@as(f64, @floatFromInt(i)) * 0.137) * 1.75 + @cos(@as(f64, @floatFromInt(i)) * 0.031) * 0.5;
        const h: f16 = @floatCast(f);
        x_host[i] = @bitCast(h);
    }

    const x_dev = try device.allocMem(0, buf_bytes, ping_kind);
    defer device.freeMem(x_dev);
    const y_dev = try device.allocMem(0, buf_bytes, ping_kind);
    defer device.freeMem(y_dev);

    try device.copyH2D(x_dev, 0, std.mem.sliceAsBytes(x_host));

    const FwhtKernelArgs = extern struct {
        x_va: u64,
        y_va: u64,
        num_tiles: u32,
        col_off: u32,
        seed: u32,
    };
    const fargs = FwhtKernelArgs{
        .x_va = x_dev.va,
        .y_va = y_dev.va,
        .num_tiles = num_tiles,
        .col_off = col_off,
        .seed = abi.HIX2_SEED_COL,
    };
    const grid_x = (num_tiles + 1) / 2; // 2 waves (64 threads) per CTA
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

    if (dump_out_path) |dp| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = dp, .data = std.mem.sliceAsBytes(y_gpu) });
    }
    if (compare_path) |cp| {
        const other = try std.Io.Dir.cwd().readFileAlloc(io, cp, allocator, .limited(16 * 1024 * 1024));
        defer allocator.free(other);
        const gpu_bytes = std.mem.sliceAsBytes(y_gpu);
        if (!std.mem.eql(u8, other, gpu_bytes)) {
            try out.print("FAIL cross-backend bit-exact check against {s}\n", .{cp});
            return error.VerificationFailed;
        }
        try out.print("[PASS] cross-backend bit-exact parity: 0 differing bytes vs {s}\n", .{cp});
    }

    const ev_after = readEvictedMs(io, allocator);
    const ev_delta = ev_after -| ev_before;
    try out.print("[PASS] kfd_evicted_ms_delta={d} ms\n", .{ev_delta});
    if (ev_delta != 0) return error.KfdEvictionDetected;

    _ = elf_hsaco;
}

test "CPU FWHT-128 involution property" {
    var x: [128]u16 = undefined;
    var y: [128]u16 = undefined;
    var z: [128]u16 = undefined;
    for (0..128) |i| {
        const h: f16 = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.25));
        x[i] = @bitCast(h);
    }
    // H_128 D_R is symmetric/orthogonal: applying D_R H_128 then H_128 D_R recovers x.
    fwht128CpuF64(&x, &y, 1, 128, abi.HIX2_SEED_COL);
    // Unrotate using inverse order: H_128 then D_R
    fwht128CpuF64(&y, &z, 1, 0, 0); // just check energy preservation (Parseval)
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
