const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const hal = @import("../hal/hal.zig");

/// Retained `.stapsdt.base` marker for ASLR-safe USDT ELF notes (`libbpf` / `bpftrace`).
export const hix2_stapsdt_base: u8 linksection(".stapsdt.base") = 0;

/// Zero-overhead USDT probe (2 × u64 args). Emits a single `nop` (`0x90`) on x86_64 Linux
/// and a `.note.stapsdt` descriptor so eBPF `uprobe`/USDT consumers can attach dynamically.
/// When no eBPF probe is attached, runtime cost is a single `nop` (0 extra branches/syscalls).
pub inline fn usdtProbe2(
    comptime provider: []const u8,
    comptime name: []const u8,
    a0: u64,
    a1: u64,
) void {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return;
    _ = &hix2_stapsdt_base;
    asm volatile (
        \\990:
        \\  nop
        \\  .pushsection .note.stapsdt,"","note"
        \\  .balign 4
        \\  .4byte 992f-991f, 994f-993f, 3
        \\991:
        \\  .asciz "stapsdt"
        \\992:
        \\  .balign 4
        \\993:
        \\  .8byte 990b
        \\  .8byte hix2_stapsdt_base
        \\  .8byte 0
        \\  .asciz "
        ++ provider ++
        \\"
        \\  .asciz "
        ++ name ++
        \\"
        \\  .asciz "8@%rdi 8@%rsi"
        \\994:
        \\  .balign 4
        \\  .popsection
        :
        : [a0] "{rdi}" (a0),
          [a1] "{rsi}" (a1),
    );
}

/// Zero-overhead USDT probe (4 × u64 args) emitting a single `nop` (`0x90`) + `.note.stapsdt`.
pub inline fn usdtProbe4(
    comptime provider: []const u8,
    comptime name: []const u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) void {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return;
    _ = &hix2_stapsdt_base;
    asm volatile (
        \\990:
        \\  nop
        \\  .pushsection .note.stapsdt,"","note"
        \\  .balign 4
        \\  .4byte 992f-991f, 994f-993f, 3
        \\991:
        \\  .asciz "stapsdt"
        \\992:
        \\  .balign 4
        \\993:
        \\  .8byte 990b
        \\  .8byte hix2_stapsdt_base
        \\  .8byte 0
        \\  .asciz "
        ++ provider ++
        \\"
        \\  .asciz "
        ++ name ++
        \\"
        \\  .asciz "8@%rdi 8@%rsi 8@%rdx 8@%rcx"
        \\994:
        \\  .balign 4
        \\  .popsection
        :
        : [a0] "{rdi}" (a0),
          [a1] "{rsi}" (a1),
          [a2] "{rdx}" (a2),
          [a3] "{rcx}" (a3),
    );
}

pub const ProfMode = enum(u8) {
    off = 0,
    step = 1,
    phase = 2,
};

pub fn parseProfModeEnv() ProfMode {
    const raw = std.c.getenv("HIX2_PROF") orelse return .off;
    const s = std.mem.sliceTo(raw, 0);
    if (std.mem.eql(u8, s, "phase") or std.mem.eql(u8, s, "2")) return .phase;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "step") or std.mem.eql(u8, s, "true")) return .step;
    return .off;
}

pub const PhaseId = enum(u8) {
    embed_hc = 0,
    ple = 1,
    hc_in = 2,
    gdn = 3,
    qsa = 4,
    moe = 5,
    lm_head = 6,
    step_total = 7,

    pub const COUNT: usize = 8;

    pub fn label(self: PhaseId) []const u8 {
        return switch (self) {
            .embed_hc => "embed_hc",
            .ple => "ple",
            .hc_in => "hc_in",
            .gdn => "gdn",
            .qsa => "qsa",
            .moe => "moe",
            .lm_head => "lm_head",
            .step_total => "step_total",
        };
    }
};

pub const EventKind = enum(u8) {
    req_enqueue = 1,
    req_admit = 2,
    req_first_tok = 3,
    req_finish = 4,
    req_cancel = 5,
    step_begin = 6,
    step_end = 7,
    gpu_phase = 8,
    ple_overlap = 9,
    smi_event = 10,
};

/// 64-byte cache-line-aligned profiler event stored in the lock-free `ProfRing`.
pub const ProfEvent = extern struct {
    ts_ns: u64 = 0,
    dur_ns: u64 = 0,
    req_id: u64 = 0,
    arg0: u64 = 0,
    arg1: u64 = 0,
    arg2: u64 = 0,
    kind: u8 = 0,
    phase_id: u8 = 0,
    flags: u16 = 0,
    tid: u32 = 0,
    reserved: [8]u8 = @splat(0),
};

comptime {
    if (@sizeOf(ProfEvent) != 64) @compileError("ProfEvent must be 64 bytes");
}

pub const RING_CAP: usize = 4096;

/// Lock-free fixed-capacity ring buffer for in-process telemetry.
pub const ProfRing = struct {
    buf: [RING_CAP]ProfEvent = undefined,
    write_seq: std.atomic.Value(u64) = .init(0),
    dropped: std.atomic.Value(u64) = .init(0),

    pub fn push(self: *ProfRing, ev: ProfEvent) void {
        const seq = self.write_seq.fetchAdd(1, .monotonic);
        self.buf[@intCast(seq & (RING_CAP - 1))] = ev;
    }

    pub fn countRecorded(self: *const ProfRing) usize {
        const n = self.write_seq.load(.acquire);
        return @intCast(@min(n, RING_CAP));
    }
};

pub const ReqTimeline = struct {
    req_id: u64 = 0,
    active: bool = false,
    cancelled: bool = false,
    enqueue_ns: u64 = 0,
    admit_ns: u64 = 0,
    first_tok_ns: u64 = 0,
    last_tok_ns: u64 = 0,
    end_ns: u64 = 0,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    output_tokens: u32 = 0,
    decode_steps: u32 = 0,
    itl_sum_ns: u64 = 0,
    itl_max_ns: u64 = 0,
};

pub const SubsystemMem = struct {
    vram_weights_bytes: u64 = 0,
    vram_state_bytes: u64 = 0,
    vram_scratch_bytes: u64 = 0,
    vram_kv_bytes: u64 = 0,
    vram_qsa_ws_bytes: u64 = 0,
    vram_moe_offload_bytes: u64 = 0,
    gtt_ple_stage_bytes: u64 = 0,
    gtt_step_io_bytes: u64 = 0,
    gtt_kv_offload_bytes: u64 = 0,
    ram_ple_bytes: u64 = 0,
    disk_spill_bytes: u64 = 0,
};

pub const PhaseSignalSlot = struct {
    sig: hal.Signal,
    phase: PhaseId,
};

pub const MAX_PHASE_SIGNALS: usize = 256;

/// KFD SMI bitmask constants matching `<linux/kfd_ioctl.h>`.
pub const KFD_SMI_EVENT_MASK_ALL_SELF: u64 =
    (1 << 0) | // VMFAULT
    (1 << 1) | // THERMAL_THROTTLE
    (1 << 4) | // MIGRATE_START
    (1 << 5) | // MIGRATE_END
    (1 << 6) | // PAGE_FAULT_START
    (1 << 7) | // PAGE_FAULT_END
    (1 << 8) | // QUEUE_EVICTION
    (1 << 9) | // QUEUE_RESTORE
    (1 << 10); // UNMAP_FROM_GPU

pub fn nowMonotonicNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const ProfSession = struct {
    allocator: std.mem.Allocator,
    mode: ProfMode,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ring: ProfRing = .{},

    // Clock calibration from AMDKFD_IOC_GET_CLOCK_COUNTERS
    clock_ok: bool = false,
    gpu_clock0: u64 = 0,
    sys_clock0: u64 = 0,
    sys_freq: u64 = 1_000_000_000,
    gpu_tick_hz: u64 = 100_000_000,

    // Unprivileged KFD SMI event fd
    smi_fd: i32 = -1,
    smi_events_read: u64 = 0,
    smi_queue_evictions: u64 = 0,
    smi_migrations: u64 = 0,
    smi_page_faults: u64 = 0,
    smi_thermals: u64 = 0,

    // Phase-level non-stalling signal pool (allocated only in `.phase` mode)
    phase_sigs: []hal.Signal = &.{},
    phase_marks: [MAX_PHASE_SIGNALS]PhaseSignalSlot = undefined,
    phase_mark_len: usize = 0,
    phase_gpu_ticks: [PhaseId.COUNT]u64 = @splat(0),
    phase_gpu_counts: [PhaseId.COUNT]u64 = @splat(0),

    // Step & concurrency accumulators
    steps_eager_graph: u64 = 0,
    steps_graph_hits: u64 = 0,
    steps_mega: u64 = 0,
    steps_ragged_mixed: u64 = 0,
    steps_host_ns: u64 = 0,
    steps_gpu_ticks: u64 = 0,
    ple_overlap_ns: u64 = 0,
    max_concurrent_c: usize = 0,

    // Request timeline ring (recent/active requests)
    reqs: std.ArrayList(ReqTimeline) = .empty,
    mem: SubsystemMem = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mode: ProfMode,
    ) !*ProfSession {
        const self = try allocator.create(ProfSession);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .mode = mode,
            .device = device,
            .q = q,
        };

        device.setQueueProfiling(q, true);
        if (device.getClockCounters(0)) |ck| {
            self.clock_ok = true;
            self.gpu_clock0 = ck.gpu_clock;
            self.sys_clock0 = ck.system_clock;
            if (ck.system_freq > 0) self.sys_freq = ck.system_freq;
        } else |_| {}

        if (device.openSmiEvents(0, KFD_SMI_EVENT_MASK_ALL_SELF)) |fd| {
            self.smi_fd = fd;
        } else |_| {}

        if (mode != .off) {
            const n_sigs: usize = if (mode == .phase) MAX_PHASE_SIGNALS else 2;
            const sigs = try allocator.alloc(hal.Signal, n_sigs);
            var inited: usize = 0;
            errdefer {
                for (0..inited) |i| device.freeSignal(0, sigs[i]);
                allocator.free(sigs);
            }
            for (0..n_sigs) |i| {
                sigs[i] = try device.allocSignal(0);
                inited += 1;
            }
            self.phase_sigs = sigs;
        }
        return self;
    }

    pub fn deinit(self: *ProfSession, gpu_idle: bool) void {
        self.drainSmiEvents();
        self.device.setQueueProfiling(self.q, false);
        if (self.smi_fd >= 0) {
            _ = linux.close(self.smi_fd);
            self.smi_fd = -1;
        }
        if (gpu_idle and self.phase_sigs.len > 0) {
            for (self.phase_sigs) |s| self.device.freeSignal(0, s);
        }
        if (self.phase_sigs.len > 0) self.allocator.free(self.phase_sigs);
        self.reqs.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    fn findOrCreateReq(self: *ProfSession, req_id: u64) *ReqTimeline {
        var i = self.reqs.items.len;
        while (i > 0) {
            i -= 1;
            if (self.reqs.items[i].req_id == req_id) return &self.reqs.items[i];
        }
        if (self.reqs.items.len >= 512) {
            _ = self.reqs.orderedRemove(0);
        }
        self.reqs.append(self.allocator, .{ .req_id = req_id, .active = true }) catch {
            return &self.reqs.items[0];
        };
        return &self.reqs.items[self.reqs.items.len - 1];
    }

    pub fn onEnqueue(self: *ProfSession, req_id: u64, prompt_tokens: usize) void {
        const now = nowMonotonicNs();
        const r = self.findOrCreateReq(req_id);
        r.enqueue_ns = now;
        r.prompt_tokens = @intCast(prompt_tokens);
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .arg0 = prompt_tokens,
            .kind = @intFromEnum(EventKind.req_enqueue),
        });
    }

    pub fn onAdmit(self: *ProfSession, req_id: u64, cached_tokens: usize) void {
        const now = nowMonotonicNs();
        const r = self.findOrCreateReq(req_id);
        r.admit_ns = now;
        r.cached_tokens = @intCast(cached_tokens);
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .arg0 = cached_tokens,
            .kind = @intFromEnum(EventKind.req_admit),
        });
    }

    pub fn onToken(self: *ProfSession, req_id: u64, token_id: u32, finished: bool) void {
        const now = nowMonotonicNs();
        const r = self.findOrCreateReq(req_id);
        if (r.first_tok_ns == 0) {
            r.first_tok_ns = now;
            self.ring.push(.{
                .ts_ns = now,
                .dur_ns = if (r.enqueue_ns > 0) now -| r.enqueue_ns else 0,
                .req_id = req_id,
                .arg0 = token_id,
                .kind = @intFromEnum(EventKind.req_first_tok),
            });
        } else if (r.last_tok_ns > 0) {
            const itl = now -| r.last_tok_ns;
            r.itl_sum_ns += itl;
            if (itl > r.itl_max_ns) r.itl_max_ns = itl;
            r.decode_steps += 1;
        }
        r.last_tok_ns = now;
        r.output_tokens += 1;
        if (finished) {
            r.end_ns = now;
            r.active = false;
            self.ring.push(.{
                .ts_ns = now,
                .dur_ns = if (r.enqueue_ns > 0) now -| r.enqueue_ns else 0,
                .req_id = req_id,
                .arg0 = r.output_tokens,
                .kind = @intFromEnum(EventKind.req_finish),
            });
        }
    }

    pub fn onCancel(self: *ProfSession, req_id: u64) void {
        const now = nowMonotonicNs();
        const r = self.findOrCreateReq(req_id);
        r.cancelled = true;
        r.end_ns = now;
        r.active = false;
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .kind = @intFromEnum(EventKind.req_cancel),
        });
    }

    pub fn allocPhaseSignal(self: *ProfSession, phase: PhaseId) ?*hal.Signal {
        if (self.mode == .off or self.phase_mark_len >= self.phase_sigs.len) return null;
        if (self.mode == .step and phase != .step_total) return null;
        const idx = self.phase_mark_len;
        self.phase_marks[idx] = .{ .sig = self.phase_sigs[idx], .phase = phase };
        self.phase_mark_len += 1;
        return &self.phase_marks[idx].sig;
    }

    pub fn resetStepPhaseMarks(self: *ProfSession) void {
        self.phase_mark_len = 0;
    }

    /// Harvest completed phase `AmdSignal.end_ts` deltas AFTER the step's `waitSignal`.
    /// Adds zero extra GPU barriers; measures elapsed GPU ticks between consecutive phase boundaries.
    pub fn harvestPhaseSignals(self: *ProfSession, step_end_ts: u64) u64 {
        var prev_ts: u64 = 0;
        var first_ts: u64 = 0;
        for (self.phase_marks[0..self.phase_mark_len]) |pm| {
            const ts = self.device.readSignalTs(&pm.sig);
            const cur_end = if (ts.end_ts != 0) ts.end_ts else ts.start_ts;
            if (cur_end == 0) continue;
            if (first_ts == 0) {
                first_ts = if (ts.start_ts != 0) ts.start_ts else cur_end;
                if (pm.phase != .step_total) {
                    const p_idx: usize = @intFromEnum(pm.phase);
                    self.phase_gpu_ticks[p_idx] += cur_end -| first_ts;
                    self.phase_gpu_counts[p_idx] += 1;
                }
                prev_ts = cur_end;
                continue;
            }
            if (cur_end >= prev_ts) {
                const p_idx: usize = @intFromEnum(pm.phase);
                self.phase_gpu_ticks[p_idx] += cur_end - prev_ts;
                self.phase_gpu_counts[p_idx] += 1;
                prev_ts = cur_end;
            }
        }
        if (self.mode == .phase and prev_ts != 0 and step_end_ts >= prev_ts) {
            const lm_idx: usize = @intFromEnum(PhaseId.lm_head);
            self.phase_gpu_ticks[lm_idx] += step_end_ts - prev_ts;
            self.phase_gpu_counts[lm_idx] += 1;
        }
        self.phase_mark_len = 0;
        if (first_ts != 0 and step_end_ts >= first_ts) {
            return step_end_ts - first_ts;
        }
        return 0;
    }

    pub fn recordStep(
        self: *ProfSession,
        host_ns: u64,
        gpu_ticks: u64,
        n_decode: usize,
        pf_toks: usize,
        is_mega: bool,
        graph_hit: bool,
        ple_ns: u64,
    ) void {
        self.steps_host_ns += host_ns;
        self.steps_gpu_ticks += gpu_ticks;
        self.ple_overlap_ns += ple_ns;
        const c = n_decode + @as(usize, if (pf_toks > 0) 1 else 0);
        if (c > self.max_concurrent_c) self.max_concurrent_c = c;
        if (is_mega) {
            self.steps_mega += 1;
        } else {
            self.steps_eager_graph += 1;
            if (graph_hit) self.steps_graph_hits += 1;
        }
        if (n_decode > 0 and pf_toks > 0) {
            self.steps_ragged_mixed += 1;
        }
        self.ring.push(.{
            .ts_ns = nowMonotonicNs(),
            .dur_ns = host_ns,
            .arg0 = gpu_ticks,
            .arg1 = (@as(u64, n_decode) << 32) | @as(u64, pf_toks),
            .arg2 = ple_ns,
            .kind = @intFromEnum(EventKind.step_end),
            .flags = (@as(u16, @intFromBool(is_mega)) << 0) | (@as(u16, @intFromBool(graph_hit)) << 1),
        });
    }

    pub fn drainSmiEvents(self: *ProfSession) void {
        if (self.smi_fd < 0) return;
        var buf: [2048]u8 = undefined;
        while (true) {
            const rc = linux.read(self.smi_fd, &buf, buf.len);
            const err = linux.errno(rc);
            if (err == .AGAIN or err == .INTR) break;
            if (err != .SUCCESS) break;
            const n: usize = @intCast(rc);
            if (n == 0) break;
            var it = std.mem.tokenizeScalar(u8, buf[0..n], '\n');
            while (it.next()) |line| {
                self.smi_events_read += 1;
                var sp = std.mem.tokenizeAny(u8, line, " \t");
                const eid_str = sp.next() orelse continue;
                const eid = std.fmt.parseInt(u32, eid_str, 10) catch continue;
                switch (eid) {
                    2 => self.smi_thermals += 1,
                    5, 6 => self.smi_migrations += 1,
                    7, 8 => self.smi_page_faults += 1,
                    9, 10 => self.smi_queue_evictions += 1,
                    else => {},
                }
            }
        }
    }

    pub fn printSummary(self: *ProfSession, out: anytype) void {
        self.drainSmiEvents();
        const total_steps = self.steps_mega + self.steps_eager_graph;
        const mean_step_ms: f64 = if (total_steps > 0)
            (@as(f64, @floatFromInt(self.steps_host_ns)) / 1.0e6) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        const mean_gpu_ms: f64 = if (total_steps > 0)
            (@as(f64, @floatFromInt(self.steps_gpu_ticks)) / 100_000.0) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        out.print(
            "[PROF] mode={s} clock_ok={} smi_fd={d} smi_events={d} (evict={d} mig={d} pf={d} therm={d}) ring_events={d}\n",
            .{
                @tagName(self.mode),
                self.clock_ok,
                self.smi_fd,
                self.smi_events_read,
                self.smi_queue_evictions,
                self.smi_migrations,
                self.smi_page_faults,
                self.smi_thermals,
                self.ring.countRecorded(),
            },
        ) catch {};
        out.print(
            "[PROF] steps={d} (mega={d} eager_graph={d} graph_hits={d} ragged={d}) max_c={d} mean_host_step={d:.3}ms mean_gpu_step={d:.3}ms ple_overlap_total={d:.2}ms\n",
            .{
                total_steps,
                self.steps_mega,
                self.steps_eager_graph,
                self.steps_graph_hits,
                self.steps_ragged_mixed,
                self.max_concurrent_c,
                mean_step_ms,
                mean_gpu_ms,
                @as(f64, @floatFromInt(self.ple_overlap_ns)) / 1.0e6,
            },
        ) catch {};
        out.print(
            "[PROF-MEM] vram(weights={d}MiB state={d}MiB scratch={d}MiB kv={d}MiB qsa_ws={d}MiB moe_off={d}MiB) gtt(ple_stage={d}MiB step_io={d}MiB kv_off={d}MiB) ram_ple={d}MiB disk_spill={d}MiB\n",
            .{
                self.mem.vram_weights_bytes / (1024 * 1024),
                self.mem.vram_state_bytes / (1024 * 1024),
                self.mem.vram_scratch_bytes / (1024 * 1024),
                self.mem.vram_kv_bytes / (1024 * 1024),
                self.mem.vram_qsa_ws_bytes / (1024 * 1024),
                self.mem.vram_moe_offload_bytes / (1024 * 1024),
                self.mem.gtt_ple_stage_bytes / (1024 * 1024),
                self.mem.gtt_step_io_bytes / (1024 * 1024),
                self.mem.gtt_kv_offload_bytes / (1024 * 1024),
                self.mem.ram_ple_bytes / (1024 * 1024),
                self.mem.disk_spill_bytes / (1024 * 1024),
            },
        ) catch {};
        if (self.mode == .phase) {
            var any_phase = false;
            for (0..PhaseId.COUNT) |pi| {
                if (self.phase_gpu_counts[pi] > 0) {
                    any_phase = true;
                    break;
                }
            }
            if (any_phase) {
                out.print("[PROF-PHASES] (non-stalling AmdSignal GPU timestamps @100MHz):\n", .{}) catch {};
                for (0..PhaseId.COUNT) |pi| {
                    const cnt = self.phase_gpu_counts[pi];
                    if (cnt == 0) continue;
                    const p_id: PhaseId = @enumFromInt(pi);
                    const tot_ms = @as(f64, @floatFromInt(self.phase_gpu_ticks[pi])) / 100_000.0;
                    const avg_us = (tot_ms * 1000.0) / @as(f64, @floatFromInt(cnt));
                    out.print("  {s:10}: count={d:6} total={d:8.3}ms avg={d:8.2}us\n", .{ p_id.label(), cnt, tot_ms, avg_us }) catch {};
                }
            }
        }
        if (self.reqs.items.len > 0) {
            var completed: usize = 0;
            var sum_wait_ms: f64 = 0;
            var sum_ttft_ms: f64 = 0;
            var sum_itl_ms: f64 = 0;
            var itl_cnt: usize = 0;
            for (self.reqs.items) |r| {
                if (r.enqueue_ns > 0 and r.admit_ns >= r.enqueue_ns) {
                    sum_wait_ms += @as(f64, @floatFromInt(r.admit_ns - r.enqueue_ns)) / 1.0e6;
                }
                if (r.first_tok_ns > r.enqueue_ns and r.enqueue_ns > 0) {
                    sum_ttft_ms += @as(f64, @floatFromInt(r.first_tok_ns - r.enqueue_ns)) / 1.0e6;
                }
                if (r.decode_steps > 0) {
                    sum_itl_ms += (@as(f64, @floatFromInt(r.itl_sum_ns)) / 1.0e6) / @as(f64, @floatFromInt(r.decode_steps));
                    itl_cnt += 1;
                }
                if (!r.active) completed += 1;
            }
            const n_req_f: f64 = @floatFromInt(self.reqs.items.len);
            out.print(
                "[PROF-REQS] tracked={d} completed={d} avg_queue_wait={d:.3}ms avg_ttft={d:.2}ms avg_itl={d:.2}ms\n",
                .{
                    self.reqs.items.len,
                    completed,
                    sum_wait_ms / n_req_f,
                    sum_ttft_ms / n_req_f,
                    if (itl_cnt > 0) sum_itl_ms / @as(f64, @floatFromInt(itl_cnt)) else 0.0,
                },
            ) catch {};
        }
        out.flush() catch {};
    }

    pub fn printSummaryDebug(self: *ProfSession) void {
        const DebugOut = struct {
            pub fn print(_: @This(), comptime fmt: []const u8, args: anytype) !void {
                std.debug.print(fmt, args);
            }
            pub fn flush(_: @This()) !void {}
        };
        self.printSummary(DebugOut{});
    }
};

test "ProfRing push wraps cleanly and USDT probe emits without error" {
    var ring = ProfRing{};
    usdtProbe2("hix2", "unit_test_2", 1, 2);
    usdtProbe4("hix2", "unit_test_4", 1, 2, 3, 4);
    for (0..RING_CAP + 37) |i| {
        ring.push(.{
            .ts_ns = @intCast(i),
            .req_id = @intCast(i),
            .kind = @intFromEnum(EventKind.step_end),
        });
    }
    try std.testing.expectEqual(@as(usize, RING_CAP), ring.countRecorded());
    try std.testing.expectEqual(@as(u64, RING_CAP + 36), ring.buf[36].req_id);
}
