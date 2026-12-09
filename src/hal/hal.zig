const std = @import("std");
pub const aql_graph = @import("aql_graph.zig");
pub const AqlGraph = aql_graph.AqlGraph;
pub const PatchKind = aql_graph.PatchKind;
pub const PatchSlot = aql_graph.PatchSlot;
pub const FallbackOp = aql_graph.FallbackOp;
pub const RawAqlPacket = aql_graph.RawAqlPacket;

pub const DEFAULT_WAIT_TIMEOUT_NS: u64 = 10_000_000_000;

pub const CPU_GFX_TARGET: u32 = 0xFFFF_FFFF;

pub const BackendKind = enum {
    kfd_aql,
    hip_thin,
    cpu,
};

pub const MemKind = enum {
    device_cached,
    device_uncached,
    host_pinned,
    host_vram_bar,
};

pub const QueuePriority = enum {
    normal,
    high,
};

pub const FenceScope = enum(u2) {
    none = 0,
    agent = 1,
    system = 2,
};

pub const DispatchOpts = struct {
    barrier: bool = true,
    acquire: ?FenceScope = null,
    release: ?FenceScope = null,
    flush_doorbell: bool = false,
    suppress_doorbell: bool = false,
};

pub const ClockCounters = struct {
    gpu_clock: u64 = 0,
    cpu_clock: u64 = 0,
    system_clock: u64 = 0,
    system_freq: u64 = 0,
};

pub const SignalTimestamps = struct {
    start_ts: u64 = 0,
    end_ts: u64 = 0,
};

pub const PhaseSignalPatch = struct {
    pkt_idx: u32,
    signal: *Signal,
};

pub const GpuBuf = struct {
    va: u64,
    size: u64,
    handle: u64,
    host_ptr: ?[*]u8,
    kind: MemKind,
    dev_idx: u32,
};

pub const ModuleHandle = struct {
    dev_idx: u32,
    idx: usize,
};

pub const KernelDesc = struct {
    module_idx: usize,
    symbol_ptr: u64,
    kernarg_size: u32,
    group_segment_size: u32,
    private_segment_size: u32,
    hidden_offset: ?u32,
};

pub const QueueHandle = struct {
    dev_idx: u32,
    idx: usize,
};

pub const Signal = struct {
    handle_va: u64,
    host_ptr: ?*volatile i64,
    hip_event: ?*anyopaque = null,

    /// GPU VA of the signal's `value` word (`AmdSignal.value` at offset +8).
    pub fn valueVa(self: Signal) u64 {
        return if (self.handle_va != 0) self.handle_va + 8 else 0;
    }
};

pub const GpuInfo = struct {
    dev_idx: u32,
    gpu_id: u32,
    drm_render_minor: u32,
    simd_count: u32,
    gfx_target: u32,
    location_id: u32 = 0,
    vram_bytes: u64 = 0,
};

pub const TopologyInfo = struct {
    backend: BackendKind,
    num_gpus: u32,
    gpus: [8]GpuInfo,
};

pub const Error = error{
    OpenFailed,
    IoctlFailed,
    MmapFailed,
    MlockFailed,
    InvalidGpu,
    OutOfMemory,
    InvalidElf,
    KernelNotFound,
    DynLibFailed,
    HipError,
    Timeout,
    Unsupported,
};

pub const DeviceHAL = struct {
    ctx: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        initDevices: *const fn (ctx: *anyopaque, gpu_indices: []const u32) Error!TopologyInfo,
        deinit: *const fn (ctx: *anyopaque) void,
        allocMem: *const fn (ctx: *anyopaque, dev: u32, bytes: usize, kind: MemKind) Error!GpuBuf,
        importDmabuf: *const fn (ctx: *anyopaque, dev: u32, dmabuf_fd: i32, size: usize) Error!GpuBuf,
        freeMem: *const fn (ctx: *anyopaque, buf: GpuBuf) void,
        enablePeerAccess: *const fn (ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: GpuBuf) Error!u64,
        loadHsaco: *const fn (ctx: *anyopaque, dev: u32, elf_bytes: []const u8) Error!ModuleHandle,
        getKernel: *const fn (ctx: *anyopaque, mod: ModuleHandle, symbol: [:0]const u8) Error!KernelDesc,
        createQueue: *const fn (ctx: *anyopaque, dev: u32, priority: QueuePriority) Error!QueueHandle,
        destroyQueue: *const fn (ctx: *anyopaque, q: QueueHandle) void,
        submitKernel: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            k: KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            lds_bytes: u32,
            kernarg_bytes: []const u8,
            signal: ?*Signal,
        ) Error!void,
        submitKernelEx: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            k: KernelDesc,
            grid: [3]u32,
            block: [3]u32,
            lds_bytes: u32,
            kernarg_bytes: []const u8,
            signal: ?*Signal,
            opts: DispatchOpts,
        ) Error!void,
        flushQueue: *const fn (ctx: *anyopaque, q: QueueHandle) void,
        submitBarrier: *const fn (ctx: *anyopaque, q: QueueHandle, deps: []const Signal, signal: ?*Signal) Error!void,
        submitBarrierEx: ?*const fn (ctx: *anyopaque, q: QueueHandle, deps: []const Signal, signal: ?*Signal, opts: DispatchOpts) Error!void = null,
        waitSignal: *const fn (ctx: *anyopaque, q: QueueHandle, sig: *Signal, timeout_ns: u64) Error!void,
        pollSignal: *const fn (ctx: *anyopaque, sig: *const Signal) bool,
        submitCopyAsync: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            dst_va: u64,
            src_va: u64,
            nbytes: usize,
            signal: ?*Signal,
        ) Error!void,
        submitCopyBatchAsync: *const fn (
            ctx: *anyopaque,
            q: QueueHandle,
            descs_va: u64,
            count_va: u64,
            max_descs: u32,
            signal: ?*Signal,
        ) Error!void,
        copyH2D: *const fn (ctx: *anyopaque, buf: GpuBuf, offset: usize, src: []const u8) Error!void,
        copyD2H: *const fn (ctx: *anyopaque, dst: []u8, buf: GpuBuf, offset: usize) Error!void,
        allocSignal: *const fn (ctx: *anyopaque, dev: u32) Error!Signal,
        freeSignal: *const fn (ctx: *anyopaque, dev: u32, sig: Signal) void,
        simdCount: *const fn (ctx: *anyopaque, dev: u32) u32,
        gfxTarget: *const fn (ctx: *anyopaque, dev: u32) u32,
        beginGraphCapture: *const fn (ctx: *anyopaque, q: QueueHandle, graph: *AqlGraph) Error!void,
        endGraphCapture: *const fn (ctx: *anyopaque, q: QueueHandle) Error!void,
        replayGraph: *const fn (ctx: *anyopaque, q: QueueHandle, graph: *const AqlGraph, signal: ?*Signal) Error!void,
        replayGraphPhases: ?*const fn (ctx: *anyopaque, q: QueueHandle, graph: *const AqlGraph, signal: ?*Signal, phase_patches: []const PhaseSignalPatch) Error!void = null,
        setQueueProfiling: ?*const fn (ctx: *anyopaque, q: QueueHandle, enable: bool) void = null,
        getClockCounters: ?*const fn (ctx: *anyopaque, dev: u32) Error!ClockCounters = null,
        readSignalTs: ?*const fn (ctx: *anyopaque, sig: *const Signal) SignalTimestamps = null,
        openSmiEvents: ?*const fn (ctx: *anyopaque, dev: u32, mask: u64) Error!i32 = null,
    };

    pub fn initDevices(self: DeviceHAL, gpu_indices: []const u32) Error!TopologyInfo {
        return self.vtable.initDevices(self.ctx, gpu_indices);
    }
    pub fn deinit(self: DeviceHAL) void {
        self.vtable.deinit(self.ctx);
    }
    pub fn allocMem(self: DeviceHAL, dev: u32, bytes: usize, kind: MemKind) Error!GpuBuf {
        return self.vtable.allocMem(self.ctx, dev, bytes, kind);
    }
    pub fn importDmabuf(self: DeviceHAL, dev: u32, dmabuf_fd: i32, size: usize) Error!GpuBuf {
        return self.vtable.importDmabuf(self.ctx, dev, dmabuf_fd, size);
    }
    pub fn freeMem(self: DeviceHAL, buf: GpuBuf) void {
        self.vtable.freeMem(self.ctx, buf);
    }
    pub fn enablePeerAccess(self: DeviceHAL, src_dev: u32, dst_dev: u32, buf: GpuBuf) Error!u64 {
        return self.vtable.enablePeerAccess(self.ctx, src_dev, dst_dev, buf);
    }
    pub fn loadHsaco(self: DeviceHAL, dev: u32, elf_bytes: []const u8) Error!ModuleHandle {
        return self.vtable.loadHsaco(self.ctx, dev, elf_bytes);
    }
    pub fn loadHsacoFile(
        self: DeviceHAL,
        allocator: std.mem.Allocator,
        io: std.Io,
        dev: u32,
        hsaco_dir: []const u8,
        filename: []const u8,
    ) !ModuleHandle {
        var path_buf: [512]u8 = undefined;
        const gfx = self.gfxTarget(dev);
        if (gfx == CPU_GFX_TARGET) {
            return try self.loadHsaco(dev, &.{});
        }
        const elf = blk_read: {
            if (gfx != 0) {
                var arch_buf: [16]u8 = undefined;
                const arch = formatGfxArch(gfx, &arch_buf);
                const arch_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}/{s}", .{ hsaco_dir, arch, filename });
                if (std.Io.Dir.cwd().readFileAlloc(io, arch_path, allocator, .limited(64 * 1024 * 1024))) |bytes| {
                    break :blk_read bytes;
                } else |err| switch (err) {
                    error.FileNotFound => {},
                    else => return err,
                }
            }
            const flat_path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ hsaco_dir, filename });
            break :blk_read try std.Io.Dir.cwd().readFileAlloc(io, flat_path, allocator, .limited(64 * 1024 * 1024));
        };
        defer allocator.free(elf);
        return try self.loadHsaco(dev, elf);
    }
    pub fn getKernel(self: DeviceHAL, mod: ModuleHandle, symbol: [:0]const u8) Error!KernelDesc {
        return self.vtable.getKernel(self.ctx, mod, symbol);
    }
    pub fn createQueue(self: DeviceHAL, dev: u32, priority: QueuePriority) Error!QueueHandle {
        return self.vtable.createQueue(self.ctx, dev, priority);
    }
    pub fn destroyQueue(self: DeviceHAL, q: QueueHandle) void {
        self.vtable.destroyQueue(self.ctx, q);
    }
    pub fn submitKernel(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*Signal,
    ) Error!void {
        return self.vtable.submitKernel(self.ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal);
    }
    pub fn submitKernelEx(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*Signal,
        opts: DispatchOpts,
    ) Error!void {
        return self.vtable.submitKernelEx(self.ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal, opts);
    }
    pub fn launch(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid_x: u32,
        block_x: u32,
        args: anytype,
        signal: ?*Signal,
    ) Error!void {
        return self.submitKernel(q, k, .{ grid_x, 1, 1 }, .{ block_x, 1, 1 }, 0, std.mem.asBytes(&args), signal);
    }
    pub fn launchEx(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        args: anytype,
        signal: ?*Signal,
        opts: DispatchOpts,
    ) Error!void {
        return self.submitKernelEx(q, k, grid, block, lds_bytes, std.mem.asBytes(&args), signal, opts);
    }
    pub fn launchAndWait(
        self: DeviceHAL,
        q: QueueHandle,
        k: KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        args: anytype,
        sig: *Signal,
        timeout_ns: u64,
    ) Error!void {
        try self.submitKernel(q, k, grid, block, lds_bytes, std.mem.asBytes(&args), sig);
        return self.waitSignal(q, sig, timeout_ns);
    }
    pub fn flushQueue(self: DeviceHAL, q: QueueHandle) void {
        self.vtable.flushQueue(self.ctx, q);
    }
    pub fn submitBarrier(self: DeviceHAL, q: QueueHandle, deps: []const Signal, signal: ?*Signal) Error!void {
        return self.vtable.submitBarrier(self.ctx, q, deps, signal);
    }
    pub fn submitBarrierEx(self: DeviceHAL, q: QueueHandle, deps: []const Signal, signal: ?*Signal, opts: DispatchOpts) Error!void {
        if (self.vtable.submitBarrierEx) |f| {
            return f(self.ctx, q, deps, signal, opts);
        }
        return self.vtable.submitBarrier(self.ctx, q, deps, signal);
    }
    pub fn waitSignal(self: DeviceHAL, q: QueueHandle, sig: *Signal, timeout_ns: u64) Error!void {
        return self.vtable.waitSignal(self.ctx, q, sig, timeout_ns);
    }
    pub fn pollSignal(self: DeviceHAL, sig: *const Signal) bool {
        return self.vtable.pollSignal(self.ctx, sig);
    }
    pub fn submitCopyAsync(
        self: DeviceHAL,
        q: QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*Signal,
    ) Error!void {
        return self.vtable.submitCopyAsync(self.ctx, q, dst_va, src_va, nbytes, signal);
    }
    pub fn submitCopyBatchAsync(
        self: DeviceHAL,
        q: QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*Signal,
    ) Error!void {
        return self.vtable.submitCopyBatchAsync(self.ctx, q, descs_va, count_va, max_descs, signal);
    }
    pub fn copyH2D(self: DeviceHAL, buf: GpuBuf, offset: usize, src: []const u8) Error!void {
        return self.vtable.copyH2D(self.ctx, buf, offset, src);
    }
    pub fn copyD2H(self: DeviceHAL, dst: []u8, buf: GpuBuf, offset: usize) Error!void {
        return self.vtable.copyD2H(self.ctx, dst, buf, offset);
    }
    pub fn allocSignal(self: DeviceHAL, dev: u32) Error!Signal {
        return self.vtable.allocSignal(self.ctx, dev);
    }
    pub fn freeSignal(self: DeviceHAL, dev: u32, sig: Signal) void {
        self.vtable.freeSignal(self.ctx, dev, sig);
    }
    pub fn simdCount(self: DeviceHAL, dev: u32) u32 {
        return self.vtable.simdCount(self.ctx, dev);
    }
    pub fn gfxTarget(self: DeviceHAL, dev: u32) u32 {
        return self.vtable.gfxTarget(self.ctx, dev);
    }
    pub fn beginGraphCapture(self: DeviceHAL, q: QueueHandle, graph: *AqlGraph) Error!void {
        return self.vtable.beginGraphCapture(self.ctx, q, graph);
    }
    pub fn endGraphCapture(self: DeviceHAL, q: QueueHandle) Error!void {
        return self.vtable.endGraphCapture(self.ctx, q);
    }
    pub fn replayGraph(self: DeviceHAL, q: QueueHandle, graph: *const AqlGraph, signal: ?*Signal) Error!void {
        return self.vtable.replayGraph(self.ctx, q, graph, signal);
    }
    pub fn replayGraphPhases(
        self: DeviceHAL,
        q: QueueHandle,
        graph: *const AqlGraph,
        signal: ?*Signal,
        phase_patches: []const PhaseSignalPatch,
    ) Error!void {
        if (phase_patches.len > 0) {
            if (self.vtable.replayGraphPhases) |f| {
                return f(self.ctx, q, graph, signal, phase_patches);
            }
        }
        return self.vtable.replayGraph(self.ctx, q, graph, signal);
    }
    pub fn setQueueProfiling(self: DeviceHAL, q: QueueHandle, enable: bool) void {
        if (self.vtable.setQueueProfiling) |f| f(self.ctx, q, enable);
    }
    pub fn getClockCounters(self: DeviceHAL, dev: u32) Error!ClockCounters {
        if (self.vtable.getClockCounters) |f| return f(self.ctx, dev);
        return error.Unsupported;
    }
    pub fn readSignalTs(self: DeviceHAL, sig: *const Signal) SignalTimestamps {
        if (self.vtable.readSignalTs) |f| return f(self.ctx, sig);
        return .{};
    }
    pub fn openSmiEvents(self: DeviceHAL, dev: u32, mask: u64) Error!i32 {
        if (self.vtable.openSmiEvents) |f| return f(self.ctx, dev, mask);
        return error.Unsupported;
    }
};

pub fn drmIoc(comptime dir: u32, comptime nr: u8, comptime T: type) u32 {
    return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, 'd') << 8) | nr;
}

pub fn drmIow(comptime nr: u8, comptime T: type) u32 {
    return drmIoc(1, nr, T);
}

pub fn drmIowr(comptime nr: u8, comptime T: type) u32 {
    return drmIoc(3, nr, T);
}

pub fn resolveMegaCtas(
    simd_count: u32,
    default_ctas: u32,
    max_ctas_cap: u32,
) u32 {
    const cu_count: u32 = if (simd_count > 0) @max(@as(u32, 1), simd_count / 2) else default_ctas;
    return @min(cu_count, max_ctas_cap);
}

/// Convert an AMDGCN architecture name (`gfx<major><minor_hex><step_hex>`,
/// e.g. `"gfx1030"` -> `100300`, `"gfx1101"` -> `110001`) into the decimal
/// `gfx_target_version` exposed by KFD sysfs topology. Falls back to `100300`
/// on malformed input.
pub fn parseGfxTarget(arch: []const u8) u32 {
    if (!std.mem.startsWith(u8, arch, "gfx")) return 100300;
    const rest = arch[3..];
    if (rest.len < 3 or rest.len > 5) return 100300;
    const step = std.fmt.parseInt(u32, rest[rest.len - 1 ..], 16) catch return 100300;
    const minor = std.fmt.parseInt(u32, rest[rest.len - 2 .. rest.len - 1], 16) catch return 100300;
    const major = std.fmt.parseInt(u32, rest[0 .. rest.len - 2], 10) catch return 100300;
    return major * 10000 + minor * 100 + step;
}

/// Format a decimal KFD `gfx_target_version` (e.g. `100300`, `110000`) into
/// an AMDGCN arch string (`"gfx1030"`, `"gfx1100"`), inverse of `parseGfxTarget`.
pub fn formatGfxArch(gfx_target: u32, buf: *[16]u8) []const u8 {
    const major = gfx_target / 10000;
    const minor = (gfx_target / 100) % 100;
    const step = gfx_target % 100;
    return std.fmt.bufPrint(buf, "gfx{d}{x}{x}", .{ major, minor, step }) catch "gfx1030";
}

test "parseGfxTarget" {
    try std.testing.expectEqual(@as(u32, 100300), parseGfxTarget("gfx1030"));
    try std.testing.expectEqual(@as(u32, 100301), parseGfxTarget("gfx1031"));
    try std.testing.expectEqual(@as(u32, 100302), parseGfxTarget("gfx1032"));
    try std.testing.expectEqual(@as(u32, 100303), parseGfxTarget("gfx1033"));
    try std.testing.expectEqual(@as(u32, 100304), parseGfxTarget("gfx1034"));
    try std.testing.expectEqual(@as(u32, 100305), parseGfxTarget("gfx1035"));
    try std.testing.expectEqual(@as(u32, 100306), parseGfxTarget("gfx1036"));
    try std.testing.expectEqual(@as(u32, 110000), parseGfxTarget("gfx1100"));
    try std.testing.expectEqual(@as(u32, 110001), parseGfxTarget("gfx1101"));
    try std.testing.expectEqual(@as(u32, 110002), parseGfxTarget("gfx1102"));
    try std.testing.expectEqual(@as(u32, 110003), parseGfxTarget("gfx1103"));
    try std.testing.expectEqual(@as(u32, 100300), parseGfxTarget("invalid"));
}

test "formatGfxArch" {
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualStrings("gfx1030", formatGfxArch(100300, &buf));
    try std.testing.expectEqualStrings("gfx1036", formatGfxArch(100306, &buf));
    try std.testing.expectEqualStrings("gfx1100", formatGfxArch(110000, &buf));
    try std.testing.expectEqualStrings("gfx1103", formatGfxArch(110003, &buf));
}
